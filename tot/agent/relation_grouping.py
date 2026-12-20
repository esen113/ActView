import collections
import copy
import hashlib
import logging
import os
import random
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from tot.agent.freebase_rule_relation_grouping import FreebaseRuleRelationGrouper
from tot.agent.kqapro_rule_relation_grouping import KQAProRuleRelationGrouper
from tot.agent.wikidata_rule_relation_grouping import WikidataRuleRelationGrouper
from tot.utils.json_fallback import safe_json_loads

logger = logging.getLogger(__name__)


def _extract_json_block(txt: str) -> str | None:
    stack, start = [], None
    for i, ch in enumerate(txt):
        if ch == "{":
            if not stack:
                start = i
            stack.append("{")
        elif ch == "}":
            if stack:
                stack.pop()
            if not stack and start is not None:
                return txt[start : i + 1]
    return None


def _heal_action_json_braces(s: str) -> str:
    if not isinstance(s, str):
        return s
    t = s.strip()
    t = re.sub(r'^\s*(Action|动作)\s*:\s*', '', t, flags=re.I)
    t = re.sub(r'("args"\s*:\s*)\{\s*\{', r'{', t)
    t = re.sub(r'\}\s*\}\s*(?=(\s*[,}\]]|\s*$))', r'}', t)
    for _ in range(2):
        t_strip = t.strip()
        if t_strip.startswith('{{') and t_strip.endswith('}}'):
            t = t_strip[1:-1]
        else:
            break
    open_n = t.count('{')
    close_n = t.count('}')
    diff = open_n - close_n
    if diff > 0 and diff <= 2:
        t = t + ('}' * diff)
    elif diff < 0 and -diff <= 2:
        t = ('{' * (-diff)) + t
    for _ in range(2):
        t_strip = t.strip()
        if t_strip.startswith('{{') and t_strip.endswith('}}'):
            t = t_strip[1:-1]
        else:
            break
    return t


def _strip_md_code_fences(s: str) -> str:
    if not isinstance(s, str):
        return s
    t = s.strip()
    t = re.sub(r'^\s*```[a-zA-Z0-9_-]*\s*', '', t)
    t = re.sub(r'\s*```\s*$', '', t)
    return t


def _preclean_action_text(s: str) -> str:
    if not isinstance(s, str):
        return s
    t = _strip_md_code_fences(s)
    t = re.sub(r'^\s*(Action|动作|行动)\s*:\s*', '', t, flags=re.I)
    return t.strip()


def _is_generic_group_label(label: str) -> bool:
    text = str(label or "").strip().lower()
    if not text:
        return True
    generic_terms = (
        "misc",
        "miscellaneous",
        "other",
        "general",
        "various",
        "residual",
        "unresolved",
    )
    return any(term in text for term in generic_terms)


@dataclass
class RelationGroupingConfig:
    threshold: int
    max_depth: int
    leaf_budget: int
    chunk_size: int
    chunk_new_group_cap: int
    backend: str = "rules"
    discovery_sample_size: int = 24
    top_min_groups: int = 3
    top_max_groups: int = 6
    child_min_groups: int = 2
    child_max_groups: int = 4
    child_split_threshold: int = 12
    misc_max_size: int = 8
    max_child_bucket_size: int = 12
    repair_max_retry: int = 2
    max_children: int = 5
    score_low_threshold: float = 1.5
    ambiguity_margin: float = 0.35
    residual_split_ratio: float = 0.2
    residual_split_min_count: int = 8
    unresolved_retry_ratio: float = 0.25
    unresolved_retry_min_count: int = 12
    child_discovery_sample_size: int = 12
    ambiguous_batch_size: int = 3
    anchor_overlap_penalty_threshold: float = 0.55
    anchor_overlap_penalty_multiplier: float = 0.25
    bucket_compression_min_neighbor_score: float = 0.2
    child_split_min_avg_score: float = 2.1
    child_split_unresolved_gate_ratio: float = 0.2
    child_split_similarity_gate_threshold: float = 0.55
    residual_rebucket_min_gain: int = 2
    generic_prefixes: Tuple[str, ...] = field(default_factory=lambda: (
        'type.object.', 'common.topic.', 'kg.object_profile.'
    ))


@dataclass
class CategoryState:
    temp_id: str
    label: str
    description: str
    example_relations: List[str]
    member_ids: List[str]
    member_count: int
    unresolved: bool = False


class RelationGroupingEngine:
    def __init__(self, llm, question: str, config: RelationGroupingConfig, role_hints=None, type_hints=None, cache_set=None):
        self.llm = llm
        self.question = str(question or '')
        self.config = config
        self.relation_grouping_threshold = int(config.threshold)
        self.relation_grouping_backend = self._normalize_relation_grouping_backend(config.backend)
        self.relation_grouping_top_min_groups = int(config.top_min_groups)
        self.relation_grouping_top_max_groups = int(config.top_max_groups)
        self.relation_grouping_child_min_groups = int(config.child_min_groups)
        self.relation_grouping_child_max_groups = int(config.child_max_groups)
        self.relation_grouping_child_split_threshold = int(config.child_split_threshold)
        self.relation_grouping_misc_max_size = int(config.misc_max_size)
        self.relation_grouping_max_child_bucket_size = int(config.max_child_bucket_size)
        self.relation_grouping_repair_max_retry = int(config.repair_max_retry)
        self.relation_grouping_max_depth = int(config.max_depth)
        self.relation_grouping_leaf_budget = int(config.leaf_budget)
        self.relation_grouping_max_children = int(config.max_children)
        self.relation_grouping_chunk_size = int(config.chunk_size)
        self.relation_grouping_chunk_new_group_cap = int(config.chunk_new_group_cap)
        self.relation_grouping_discovery_sample_size = int(config.discovery_sample_size)
        self.relation_grouping_score_low_threshold = float(config.score_low_threshold)
        self.relation_grouping_ambiguity_margin = float(config.ambiguity_margin)
        self.relation_grouping_residual_split_ratio = float(config.residual_split_ratio)
        self.relation_grouping_residual_split_min_count = int(config.residual_split_min_count)
        self.relation_grouping_unresolved_retry_ratio = float(config.unresolved_retry_ratio)
        self.relation_grouping_unresolved_retry_min_count = int(config.unresolved_retry_min_count)
        self.relation_grouping_child_discovery_sample_size = int(config.child_discovery_sample_size)
        self.relation_grouping_ambiguous_batch_size = int(config.ambiguous_batch_size)
        self.relation_grouping_anchor_overlap_penalty_threshold = float(config.anchor_overlap_penalty_threshold)
        self.relation_grouping_anchor_overlap_penalty_multiplier = float(config.anchor_overlap_penalty_multiplier)
        self.relation_grouping_bucket_compression_min_neighbor_score = float(config.bucket_compression_min_neighbor_score)
        self.relation_grouping_child_split_min_avg_score = float(config.child_split_min_avg_score)
        self.relation_grouping_child_split_unresolved_gate_ratio = float(config.child_split_unresolved_gate_ratio)
        self.relation_grouping_child_split_similarity_gate_threshold = float(config.child_split_similarity_gate_threshold)
        self.relation_grouping_residual_rebucket_min_gain = int(config.residual_rebucket_min_gain)
        self._relation_group_generic_prefixes = tuple(config.generic_prefixes)
        self._relation_role_hints = dict(role_hints or {})
        self._relation_type_parent_hints = dict(type_hints or {})
        self._relation_group_cache_set = cache_set if isinstance(cache_set, dict) else {}
        self._last_relation_grouping_debug: Dict[str, Any] = {}
        self._profile_writer = getattr(self, "_profile_writer", None)
        self._profile_context = getattr(self, "_profile_context", {}) or {}

    @staticmethod
    def _normalize_relation_grouping_backend(value: Any = None) -> str:
        raw = str(value or os.getenv("TOT_REL_GROUPING_BACKEND", "rules") or "rules").strip().lower()
        aliases = {
            "rule": "rules",
            "freebase_rule": "rules",
            "freebase_rules": "rules",
            "rule_trie": "rules",
            "trie": "rules",
            "legacy": "llm",
            "openai": "llm",
        }
        backend = aliases.get(raw, raw)
        if backend not in {"rules", "llm", "hybrid"}:
            return "rules"
        return backend

    @property
    def last_debug(self) -> Dict[str, Any]:
        return copy.deepcopy(self._last_relation_grouping_debug or {})

    def _profile_payload(self, **extra: Any) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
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

    def _emit_grouping_llm_call(
        self,
        *,
        callsite: str,
        prompt_text: str,
        prompt_tokens: Optional[int],
        raw_output: Any,
        duration_ms: float,
        ok: bool,
        attempt: int,
        mode: str,
        log_key: str,
        node_id: str,
        item_ids: Sequence[str],
        parent_label: str = "",
        stage_kind: str = "",
        errors: Optional[Sequence[str]] = None,
        parse_ok: Optional[bool] = None,
        validate_ok: Optional[bool] = None,
        exception_type: str = "",
        exception_message: str = "",
    ) -> None:
        writer = getattr(self, "_grouping_llm_call_writer", None)
        if writer is None:
            return
        payload = self._profile_payload(
            question=str(getattr(self, "question", "") or ""),
            callsite=str(callsite or "").strip() or "unknown",
            mode=str(mode or "").strip(),
            log_key=str(log_key or "").strip(),
            node_id=str(node_id or "").strip(),
            parent_label=str(parent_label or "").strip(),
            stage_kind=str(stage_kind or "").strip(),
            attempt=int(max(1, int(attempt or 1))),
            item_ids=[str(rid).strip() for rid in item_ids if str(rid).strip()],
            item_count=len([str(rid).strip() for rid in item_ids if str(rid).strip()]),
            prompt_full=str(prompt_text or ""),
            prompt_chars=len(str(prompt_text or "")),
            prompt_tokens=prompt_tokens,
            raw_output_full=str(raw_output or ""),
            raw_output_chars=len(str(raw_output or "")),
            duration_ms=float(duration_ms or 0.0),
            ok=bool(ok),
            parse_ok=parse_ok,
            validate_ok=validate_ok,
            errors=[str(err).strip() for err in (errors or []) if str(err).strip()],
            exception_type=str(exception_type or "").strip(),
            exception_message=str(exception_message or "").strip(),
        )
        try:
            writer.emit("grouping_llm_call", level="trace", **payload)
        except Exception:
            pass

    def classify_set_relations(self, *, step_idx: Optional[int], ordered_relations: Sequence[str], depth: int) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        return self._classify_set_relations_once(step_idx=step_idx, ordered_relations=ordered_relations, depth=depth)

    def project_to_node(self, grouped_union_meta: Dict[str, Any], node_rel_set: Set[str]) -> Optional[Dict[str, Any]]:
        return self._project_grouped_to_node(grouped_union_meta, node_rel_set)

    def _normalize_grouping_ids(self, raw: Any) -> List[str]:
        if raw is None:
            return []
        if isinstance(raw, (list, tuple, set)):
            seq = raw
        else:
            seq = [raw]
        out: List[str] = []
        for x in seq:
            s = str(x or "").strip()
            if s and s not in out:
                out.append(s)
        return out

    def _truncate_grouping_debug_text(self, raw: Any, *, limit: int = 4000) -> str:
        txt = str(raw or "").strip()
        if not txt:
            return ""
        lim = max(200, int(limit or 0))
        if len(txt) <= lim:
            return txt
        keep = max(80, lim - 32)
        return txt[:keep] + f"... <truncated {len(txt) - keep} chars>"

    def _include_full_grouping_debug_text(self) -> bool:
        raw = str(os.getenv("TOT_GROUPING_DEBUG_FULL_TEXT", "1") or "").strip().lower()
        return raw not in {"0", "false", "no", "off"}

    def _include_assignment_item_logs(self) -> bool:
        raw = str(os.getenv("TOT_GROUPING_DEBUG_ASSIGNMENT_ITEMS", "1") or "").strip().lower()
        return raw not in {"0", "false", "no", "off"}

    def _prompt_token_count(self, text: Any) -> Optional[int]:
        if not isinstance(text, str) or not text.strip():
            return None
        enc = getattr(getattr(self, "llm", None), "enc", None)
        if enc is None or not hasattr(enc, "encode"):
            return None
        try:
            return int(len(enc.encode(text)))
        except Exception:
            return None

    def _summarize_grouping_run_logs(
        self,
        run_logs: Any,
        *,
        max_paths: int = 8,
        max_failures: int = 4,
    ) -> Dict[str, Any]:
        if not isinstance(run_logs, dict):
            return {
                "run_log_count": 0,
                "failed_run_paths": [],
                "failed_run_logs": {},
                "top_run_log": {},
            }
        keys = [str(k) for k in run_logs.keys() if str(k).strip()]
        top_log = copy.deepcopy(run_logs.get("__top__") or {})
        if not top_log and keys:
            top_log = copy.deepcopy(run_logs.get(keys[0]) or {})
        failed_paths: List[str] = []
        failed_logs: Dict[str, Any] = {}
        for key in keys:
            rec = run_logs.get(key)
            if not isinstance(rec, dict):
                continue
            attempts = rec.get("attempts") or []
            has_failure = any(str(a.get("status") or "").strip() != "ok" for a in attempts if isinstance(a, dict))
            if not has_failure:
                final_errors = [str(err).strip() for err in (rec.get("final_errors") or []) if str(err).strip()]
                has_failure = bool(final_errors)
            if not has_failure:
                continue
            failed_paths.append(key)
            if len(failed_logs) < max_failures:
                failed_logs[key] = copy.deepcopy(rec)
        return {
            "run_log_count": len(keys),
            "run_log_paths_sample": keys[:max_paths],
            "failed_run_paths": failed_paths,
            "failed_run_logs": failed_logs,
            "top_run_log": top_log,
        }

    def _relation_grouping_key(
        self,
        node_id: str,
        entries: Sequence[Tuple[str, str]],
        depth: int,
    ) -> Tuple[str, str, str, str, int]:
        q = str(getattr(self, "question", "") or "")
        qhash = hashlib.sha1(q.encode("utf-8")).hexdigest()[:16] if q else "noq"
        rels = sorted({str(rel).strip() for rel, _ in entries if rel})
        sig = hashlib.sha1("\n".join(rels).encode("utf-8")).hexdigest()[:20] if rels else "empty"
        backend = self._normalize_relation_grouping_backend(getattr(self, "relation_grouping_backend", None))
        return (backend, qhash, str(node_id), sig, int(depth))

    def _relation_grouping_signature(self, relations: Sequence[str]) -> str:
        rels = [str(rel).strip() for rel in relations if str(rel).strip()]
        if not rels:
            return "empty"
        return hashlib.sha1("\n".join(rels).encode("utf-8")).hexdigest()[:20]

    def _relation_grouping_set_key(
        self,
        relations: Sequence[str],
        depth: int,
    ) -> Tuple[str, str, str, int]:
        q = str(getattr(self, "question", "") or "")
        qhash = hashlib.sha1(q.encode("utf-8")).hexdigest()[:16] if q else "noq"
        sig = self._relation_grouping_signature(relations)
        backend = self._normalize_relation_grouping_backend(getattr(self, "relation_grouping_backend", None))
        return (backend, qhash, sig, int(depth))

    def _parse_grouping_response_obj(self, raw: Any) -> Optional[Dict[str, Any]]:
        obj = self._parse_grouping_json_value(raw)
        return obj if isinstance(obj, dict) else None

    def _ensure_relation_grouping_resources(self) -> None:
        if not hasattr(self, "relation_grouping_backend"):
            self.relation_grouping_backend = self._normalize_relation_grouping_backend(None)
        else:
            self.relation_grouping_backend = self._normalize_relation_grouping_backend(
                getattr(self, "relation_grouping_backend", None)
            )
        if not hasattr(self, "relation_grouping_top_min_groups"):
            self.relation_grouping_top_min_groups = int(os.getenv("TOT_REL_GROUPING_TOP_MIN_GROUPS", "3"))
        if not hasattr(self, "relation_grouping_top_max_groups"):
            self.relation_grouping_top_max_groups = int(os.getenv("TOT_REL_GROUPING_TOP_MAX_GROUPS", "6"))
        if not hasattr(self, "relation_grouping_child_min_groups"):
            self.relation_grouping_child_min_groups = int(os.getenv("TOT_REL_GROUPING_CHILD_MIN_GROUPS", "2"))
        if not hasattr(self, "relation_grouping_child_max_groups"):
            self.relation_grouping_child_max_groups = int(os.getenv("TOT_REL_GROUPING_CHILD_MAX_GROUPS", "4"))
        if not hasattr(self, "relation_grouping_child_split_threshold"):
            self.relation_grouping_child_split_threshold = int(os.getenv("TOT_REL_GROUPING_CHILD_SPLIT_THRESHOLD", "12"))
        if not hasattr(self, "relation_grouping_misc_max_size"):
            self.relation_grouping_misc_max_size = int(os.getenv("TOT_REL_GROUPING_MISC_MAX_SIZE", "8"))
        if not hasattr(self, "relation_grouping_max_child_bucket_size"):
            self.relation_grouping_max_child_bucket_size = int(os.getenv("TOT_REL_GROUPING_MAX_CHILD_BUCKET_SIZE", "12"))
        if not hasattr(self, "relation_grouping_repair_max_retry"):
            self.relation_grouping_repair_max_retry = int(os.getenv("TOT_REL_GROUPING_REPAIR_MAX_RETRY", "2"))
        if not hasattr(self, "relation_grouping_max_depth"):
            self.relation_grouping_max_depth = int(os.getenv("TOT_REL_GROUP_MAX_DEPTH", "4"))
        if not hasattr(self, "relation_grouping_leaf_budget"):
            self.relation_grouping_leaf_budget = int(os.getenv("TOT_REL_GROUP_LEAF_BUDGET", "8"))
        if not hasattr(self, "relation_grouping_max_children"):
            self.relation_grouping_max_children = int(os.getenv("TOT_REL_GROUP_MAX_CHILDREN", "5"))
        if not hasattr(self, "relation_grouping_chunk_size"):
            self.relation_grouping_chunk_size = int(os.getenv("TOT_REL_GROUPING_CHUNK_SIZE", "50"))
        if not hasattr(self, "relation_grouping_chunk_new_group_cap"):
            self.relation_grouping_chunk_new_group_cap = int(os.getenv("TOT_REL_GROUPING_CHUNK_NEW_GROUP_CAP", "2"))
        if not hasattr(self, "relation_grouping_discovery_sample_size"):
            self.relation_grouping_discovery_sample_size = int(os.getenv("TOT_REL_GROUPING_DISCOVERY_SAMPLE_SIZE", "24"))
        if not hasattr(self, "relation_grouping_score_low_threshold"):
            self.relation_grouping_score_low_threshold = float(os.getenv("TOT_REL_GROUPING_SCORE_LOW_THRESHOLD", "1.5"))
        if not hasattr(self, "relation_grouping_ambiguity_margin"):
            self.relation_grouping_ambiguity_margin = float(os.getenv("TOT_REL_GROUPING_AMBIGUITY_MARGIN", "0.35"))
        if not hasattr(self, "relation_grouping_residual_split_ratio"):
            self.relation_grouping_residual_split_ratio = float(os.getenv("TOT_REL_GROUPING_RESIDUAL_SPLIT_RATIO", "0.35"))
        if not hasattr(self, "relation_grouping_residual_split_min_count"):
            self.relation_grouping_residual_split_min_count = int(os.getenv("TOT_REL_GROUPING_RESIDUAL_SPLIT_MIN_COUNT", "12"))
        if not hasattr(self, "relation_grouping_unresolved_retry_ratio"):
            self.relation_grouping_unresolved_retry_ratio = float(os.getenv("TOT_REL_GROUPING_UNRESOLVED_RETRY_RATIO", "0.25"))
        if not hasattr(self, "relation_grouping_unresolved_retry_min_count"):
            self.relation_grouping_unresolved_retry_min_count = int(os.getenv("TOT_REL_GROUPING_UNRESOLVED_RETRY_MIN_COUNT", "12"))
        if not hasattr(self, "relation_grouping_child_discovery_sample_size"):
            self.relation_grouping_child_discovery_sample_size = int(os.getenv("TOT_REL_GROUPING_CHILD_DISCOVERY_SAMPLE_SIZE", "12"))
        if not hasattr(self, "relation_grouping_ambiguous_batch_size"):
            self.relation_grouping_ambiguous_batch_size = int(os.getenv("TOT_REL_GROUPING_AMBIGUOUS_BATCH_SIZE", "3"))
        if not hasattr(self, "relation_grouping_anchor_overlap_penalty_threshold"):
            self.relation_grouping_anchor_overlap_penalty_threshold = float(os.getenv("TOT_REL_GROUPING_ANCHOR_OVERLAP_PENALTY_THRESHOLD", "0.55"))
        if not hasattr(self, "relation_grouping_anchor_overlap_penalty_multiplier"):
            self.relation_grouping_anchor_overlap_penalty_multiplier = float(os.getenv("TOT_REL_GROUPING_ANCHOR_OVERLAP_PENALTY_MULTIPLIER", "0.25"))
        if not hasattr(self, "_relation_group_generic_prefixes"):
            self._relation_group_generic_prefixes = (
                "type.object.",
                "common.topic.",
                "kg.object_profile.",
            )
        if hasattr(self, "_relation_role_hints") and hasattr(self, "_relation_type_parent_hints"):
            return

        ontology_dir = os.path.join(os.path.dirname(__file__), "..", "ontology")
        if not os.path.isdir(ontology_dir):
            ontology_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "ontology",
            )

        role_hints: Dict[str, Dict[str, str]] = {}
        try:
            path = os.path.join(ontology_dir, "fb_roles.tsv")
            with open(path, "r", encoding="utf-8") as fp:
                for line in fp:
                    cols = [c.strip() for c in line.rstrip("\n").split("\t")]
                    if len(cols) < 3:
                        cols = [c.strip() for c in line.rstrip("\n").split()]
                    if len(cols) < 3:
                        continue
                    src_t, rel, dst_t = cols[0], cols[1], cols[2]
                    if rel:
                        role_hints[rel] = {"src": src_t, "dst": dst_t}
        except Exception:
            role_hints = {}

        type_parent_hints: Dict[str, str] = {}
        try:
            path = os.path.join(ontology_dir, "fb_types.tsv")
            with open(path, "r", encoding="utf-8") as fp:
                for line in fp:
                    cols = [c.strip() for c in line.rstrip("\n").split("\t")]
                    if len(cols) < 3:
                        cols = [c.strip() for c in line.rstrip("\n").split()]
                    if len(cols) < 3:
                        continue
                    typ, _, parent = cols[0], cols[1], cols[2]
                    if typ:
                        type_parent_hints[typ] = parent
        except Exception:
            type_parent_hints = {}

        self._relation_role_hints = role_hints
        self._relation_type_parent_hints = type_parent_hints

    def _relation_type_hint(self, rel: str) -> Tuple[str, str]:
        self._ensure_relation_grouping_resources()
        rec = (getattr(self, "_relation_role_hints", {}) or {}).get(str(rel or "").strip()) or {}
        src = str(rec.get("src") or "").strip()
        dst = str(rec.get("dst") or "").strip()
        return src, dst

    def _normalize_grouping_type_hint(self, type_name: str) -> str:
        t = str(type_name or "").strip()
        if not t:
            return "unknown"
        parent = (getattr(self, "_relation_type_parent_hints", {}) or {}).get(t)
        if parent and parent != t:
            return f"{t} ({parent})"
        return t

    def _is_generic_relation_for_grouping(self, rel: str) -> bool:
        rel_s = str(rel or "").strip()
        if not rel_s:
            return False
        prefixes = tuple(getattr(self, "_relation_group_generic_prefixes", ()) or ())
        if prefixes and rel_s.startswith(prefixes):
            return True
        return rel_s in {
            "common.topic.article",
            "common.topic.image",
            "common.topic.webpage",
            "common.topic.topic_equivalent_webpage",
            "common.topic.topical_webpage",
            "common.topic.notable_types",
            "common.topic.notable_for",
            "type.object.type",
        }

    def _relation_family_hint(self, rel: str, question: str) -> str:
        rel_s = str(rel or "").strip().lower()
        q = str(question or "").strip().lower()
        if self._is_generic_relation_for_grouping(rel_s):
            return "metadata"
        rules = [
            ("location", ("location", "city", "country", "state", "province", "region", "place", "headquarters")),
            ("time", ("date", "year", "from", "to", "start", "end", "founded", "founded", "release", "birth", "death")),
            ("people_role", ("person", "people", "actor", "character", "coach", "owner", "member", "spouse", "parent", "child", "founder")),
            ("education", ("school", "university", "college", "student", "faculty", "alumni", "institution", "department")),
            ("sports", ("sport", "sports", "team", "player", "coach", "league", "draft", "season", "match")),
            ("media_work", ("film", "music", "album", "track", "recording", "book", "tv", "fiction", "character", "concert")),
            ("organization", ("organization", "company", "business", "board", "leadership", "employment", "employer")),
            ("ranking_stats", ("rank", "ranking", "score", "count", "number", "stat", "award", "list")),
        ]
        hay = f"{rel_s} || {q}"
        for label, keywords in rules:
            if any(tok in hay for tok in keywords):
                return label
        return "general"

    def _build_relation_grouping_items(
        self,
        *,
        id_to_rel: Dict[str, str],
    ) -> List[Dict[str, Any]]:
        self._ensure_relation_grouping_resources()
        question = str(getattr(self, "question", "") or "").strip()
        items: List[Dict[str, Any]] = []
        for rid, rel in id_to_rel.items():
            rel_s = str(rel or "").strip()
            src_t, dst_t = self._relation_type_hint(rel_s)
            src_hint = self._normalize_grouping_type_hint(src_t)
            dst_hint = self._normalize_grouping_type_hint(dst_t)
            family = self._relation_family_hint(rel_s, question)
            if family == "metadata":
                relevance = "generic metadata/profile relation; usually low-value unless no answer-bearing relation exists"
            elif family == "location":
                relevance = "likely useful for location lookup or containment reasoning"
            elif family == "time":
                relevance = "likely useful for time/date/year lookup"
            elif family == "people_role":
                relevance = "likely useful for person/role linkage"
            elif family == "education":
                relevance = "likely useful for school/university/alumni reasoning"
            elif family == "sports":
                relevance = "likely useful for sports/team/player reasoning"
            elif family == "media_work":
                relevance = "likely useful for film/music/book/character reasoning"
            elif family == "organization":
                relevance = "likely useful for organization/company reasoning"
            elif family == "ranking_stats":
                relevance = "likely useful for ranking/statistics or award-style lookup"
            else:
                relevance = "general relation; usefulness depends on the current question"
            if src_t and dst_t:
                example = f"typically links {src_hint} to {dst_hint}"
            elif src_t:
                example = f"typically originates from {src_hint}"
            elif dst_t:
                example = f"typically points to {dst_hint}"
            else:
                example = "use relation namespace and question intent to infer usefulness"
            items.append(
                {
                    "id": str(rid),
                    "relation": rel_s,
                    "src_type_hint": src_hint,
                    "dst_type_hint": dst_hint,
                    "example_hint": example,
                    "question_relevance_hint": relevance,
                    "_family": family,
                    "_is_generic": self._is_generic_relation_for_grouping(rel_s),
                }
            )
        return items

    def _prefilter_relation_grouping_items(
        self,
        items: Sequence[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
        core: List[Dict[str, Any]] = []
        metadata_ids: List[str] = []
        metadata_rels: List[str] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            rid = str(item.get("id") or "").strip()
            rel = str(item.get("relation") or "").strip()
            if item.get("_is_generic"):
                if rid:
                    metadata_ids.append(rid)
                if rel:
                    metadata_rels.append(rel)
            else:
                core.append(item)
        top_specs: List[Dict[str, Any]] = []
        if metadata_ids:
            top_specs.append(
                {
                    "label": "Metadata / Profile",
                    "ids": list(metadata_ids),
                    "children": [],
                    "_source": "prefilter",
                }
            )
        return core, top_specs, {
            "prefiltered_relation_ids": list(metadata_ids),
            "prefiltered_relations": list(metadata_rels),
        }

    def _format_relation_items_for_prompt(
        self,
        items: Sequence[Dict[str, Any]],
        *,
        include_family: bool = False,
    ) -> str:
        lines: List[str] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            parts = [
                f"- {item.get('id')}",
                str(item.get("relation") or "").strip() or "-",
                f"src={item.get('src_type_hint')}",
                f"dst={item.get('dst_type_hint')}",
            ]
            if include_family:
                parts.append(f"family={item.get('_family') or 'general'}")
            lines.append(" | ".join(parts))
        return "\n".join(lines).strip()

    def _format_bucket_spec_summaries_for_prompt(
        self,
        states: Sequence[Dict[str, Any]],
        *,
        include_scores: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> str:
        lines: List[str] = []
        score_map = include_scores or {}
        for state in states:
            if not isinstance(state, dict):
                continue
            bucket_id = str(state.get("temp_id") or "").strip()
            if not bucket_id:
                continue
            anchors = [str(rel).strip() for rel in (state.get("anchor_relations") or []) if str(rel).strip()]
            negatives = [str(x).strip() for x in (state.get("negative_cues") or []) if str(x).strip()]
            parts = [
                f"- {bucket_id}",
                f"label={str(state.get('label') or '').strip() or bucket_id}",
                f"count={int(state.get('member_count') or 0)}",
                f"anchors={', '.join(anchors[:2]) if anchors else '-'}",
            ]
            if negatives:
                parts.append(f"negative={', '.join(negatives[:2])}")
            if bucket_id in score_map:
                parts.append(f"score={score_map[bucket_id]:.2f}")
            lines.append(" | ".join(parts))
        return "\n".join(lines).strip()

    def _build_bucket_discovery_prompt(
        self,
        *,
        node_id: str,
        items: Sequence[Dict[str, Any]],
        min_groups: int,
        max_groups: int,
        stage_kind: str,
        parent_label: str = "",
    ) -> str:
        header = "Task: propose bucket specifications for this batch of relations."
        if stage_kind == "residual_split":
            header = "Task: refine this residual relation set into a few narrower replacement buckets."
        elif stage_kind == "child_split":
            header = "Task: propose child bucket specifications for this parent relation bucket."
        extra_rules: List[str] = []
        if stage_kind == "residual_split":
            extra_rules.extend(
                [
                    "- These relations are leftover residuals; do NOT recreate broad top-level categories.",
                    "- Favor narrower, more concrete buckets than the previous pass.",
                ]
            )
        return "\n".join(
            [
                "You are a strict JSON planner for graph relation buckets.",
                f"Question: {str(getattr(self, 'question', '') or '').strip()}",
                f"Grouping scope: {str(node_id or '').strip()}",
                *( [f"Parent bucket: {str(parent_label or '').strip()}"] if str(parent_label or "").strip() else [] ),
                header,
                "",
                "Return bucket specs only. Do NOT try to assign every relation ID.",
                "",
                "Hard constraints:",
                f"- Return {min_groups} to {max_groups} buckets when feasible.",
                "- Use ONLY the provided relation IDs for anchors.",
                "- Each bucket must include 1 to 3 anchor relation IDs.",
                "- Do NOT use Misc / Other / General / Unresolved as a bucket label.",
                "- Buckets should be operationally distinct and useful for next-step graph decisions.",
                "- Negative cues are optional short hints for what should NOT go into the bucket.",
                *extra_rules,
                "",
                "Relation items:",
                self._format_relation_items_for_prompt(items),
                "",
                'Return JSON only with schema: {"buckets":[{"bucket_id":"B01","label":"...","description":"...","anchors":["R0001"],"negative_cues":["metadata"]}]}',
            ]
        ).strip()

    def _build_relation_grouping_top_prompt(
        self,
        *,
        node_id: str,
        items: Sequence[Dict[str, Any]],
        min_groups: Optional[int] = None,
        max_groups: Optional[int] = None,
    ) -> str:
        return self._build_bucket_discovery_prompt(
            node_id=node_id,
            items=items,
            min_groups=max(1, int(min_groups if min_groups is not None else getattr(self, "relation_grouping_top_min_groups", 3))),
            max_groups=max(1, int(max_groups if max_groups is not None else getattr(self, "relation_grouping_top_max_groups", 6))),
            stage_kind="bucket_discovery",
        )

    def _build_relation_grouping_child_prompt(
        self,
        *,
        node_id: str,
        parent_label: str,
        items: Sequence[Dict[str, Any]],
        min_groups: Optional[int] = None,
        max_groups: Optional[int] = None,
    ) -> str:
        return self._build_bucket_discovery_prompt(
            node_id=node_id,
            items=items,
            min_groups=max(1, int(min_groups if min_groups is not None else getattr(self, "relation_grouping_child_min_groups", 2))),
            max_groups=max(1, int(max_groups if max_groups is not None else getattr(self, "relation_grouping_child_max_groups", 5))),
            stage_kind="child_split",
            parent_label=parent_label,
        )

    def _build_ambiguous_assignment_prompt(
        self,
        *,
        node_id: str,
        candidate_states: Sequence[Dict[str, Any]],
        ambiguous_items: Sequence[Dict[str, Any]],
    ) -> str:
        item_lines: List[str] = []
        for item in ambiguous_items:
            if not isinstance(item, dict):
                continue
            score_map = item.get("candidate_scores") or {}
            item_lines.append(
                " | ".join(
                    [
                        f"- {item.get('id')}",
                        str(item.get("relation") or "").strip() or "-",
                        f"src={item.get('src_type_hint') or 'unknown'}",
                        f"dst={item.get('dst_type_hint') or 'unknown'}",
                        f"candidates={', '.join(f'{cid}:{score_map.get(cid, 0.0):.2f}' for cid in list(score_map.keys())[:3]) or '-'}",
                    ]
                )
            )
        return "\n".join(
            [
                "You are resolving ambiguous relation-to-bucket assignments.",
                f"Question: {str(getattr(self, 'question', '') or '').strip()}",
                f"Grouping scope: {str(node_id or '').strip()}",
                "",
                "Existing buckets:",
                self._format_bucket_spec_summaries_for_prompt(candidate_states),
                "",
                "Ambiguous relation items:",
                "\n".join(item_lines).strip() or "-",
                "",
                "Rules:",
                "- For each relation ID, choose exactly one existing bucket_id or __RESIDUAL__.",
                "- Do NOT create new buckets.",
                "- Prefer the single best operational bucket.",
                "",
                'Return JSON only with schema: {"decisions":[{"id":"R0001","bucket_id":"grp_01"},{"id":"R0002","bucket_id":"__RESIDUAL__"}]}',
            ]
        ).strip()

    def _build_relation_grouping_repair_prompt(
        self,
        *,
        mode: str,
        node_id: str,
        items: Sequence[Dict[str, Any]],
        previous_output: Any,
        errors: Sequence[str],
        parent_label: str = "",
    ) -> str:
        scope_lines = [
            "Your previous JSON grouping was invalid.",
            f"Question: {str(getattr(self, 'question', '') or '').strip()}",
            f"Grouping scope: {str(node_id or '').strip()}",
        ]
        if mode == "child":
            scope_lines.append(f"Parent group label: {str(parent_label or '').strip()}")
        scope_lines.extend(
            [
                "",
                "Relation items:",
                self._format_relation_items_for_prompt(items),
                "",
                "Previous output:",
                str(previous_output or "").strip() or "<empty>",
                "",
                "Validation errors:",
            ]
        )
        for err in errors:
            scope_lines.append(f"- {err}")
        scope_lines.extend(
            [
                "",
                "Requirements:",
                "- Use ONLY the provided relation IDs in members.",
                "- Every relation ID must appear exactly once.",
                "- Keep groups compact and coherent.",
                "- Separate metadata/noise from answer-bearing relations.",
                "- Do NOT use a large Misc/Other group.",
            ]
        )
        if mode == "top":
            scope_lines.append("- Return 3 to 6 top-level groups when feasible.")
        else:
            scope_lines.append("- Return 2 to 5 child groups when feasible.")
        scope_lines.extend(
            [
                "",
                'Return corrected JSON only with schema: {"groups":[{"label":"...", "members":["R0001","R0002"]}]}',
            ]
        )
        return "\n".join(scope_lines).strip()

    def _shuffle_relation_grouping_items(
        self,
        items: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        out = [copy.deepcopy(item) for item in items if isinstance(item, dict)]
        random.shuffle(out)
        return out

    def _build_incremental_category_state(
        self,
        *,
        temp_id: str,
        label: str,
        description: str,
        member_ids: Sequence[str],
        id_to_rel: Dict[str, str],
        unresolved: bool = False,
    ) -> Dict[str, Any]:
        ids: List[str] = []
        seen: Set[str] = set()
        for rid in member_ids or []:
            rid_s = str(rid).strip()
            if not rid_s or rid_s not in id_to_rel or rid_s in seen:
                continue
            seen.add(rid_s)
            ids.append(rid_s)
        rels = [id_to_rel[rid] for rid in ids if rid in id_to_rel]
        return {
            "temp_id": str(temp_id or "").strip(),
            "label": str(label or "").strip() or "Group",
            "description": str(description or "").strip() or str(label or "").strip() or "Group",
            "example_relations": rels[:2],
            "member_ids": ids,
            "member_count": len(ids),
            "unresolved": bool(unresolved),
        }

    def _format_category_summaries_for_prompt(
        self,
        states: Sequence[Dict[str, Any]],
    ) -> str:
        lines: List[str] = []
        for state in states:
            if not isinstance(state, dict):
                continue
            temp_id = str(state.get("temp_id") or "").strip()
            if not temp_id:
                continue
            examples = [str(rel).strip() for rel in (state.get("example_relations") or []) if str(rel).strip()]
            lines.extend(
                [
                    f"- {temp_id}",
                    f"  label: {str(state.get('label') or '').strip() or temp_id}",
                    f"  short_description: {str(state.get('description') or '').strip() or '-'}",
                    f"  member_count: {int(state.get('member_count') or 0)}",
                    f"  examples: {', '.join(examples[:2]) if examples else '-'}",
                ]
            )
        return "\n".join(lines).strip()

    def _build_group_prompt_views(
        self,
        groups: Sequence[Dict[str, Any]],
        *,
        id_to_rel: Dict[str, str],
    ) -> List[Dict[str, Any]]:
        views: List[Dict[str, Any]] = []
        for idx, group in enumerate(groups or [], 1):
            if not isinstance(group, dict):
                continue
            ids = [str(rid).strip() for rid in (group.get("ids") or []) if str(rid).strip() in id_to_rel]
            views.append(
                {
                    "group_id": f"G{idx:02d}",
                    "index": idx - 1,
                    "label": str(group.get("label") or "").strip() or f"Group {idx}",
                    "description": str(group.get("description") or "").strip() or str(group.get("label") or "").strip() or f"Group {idx}",
                    "ids": ids,
                    "examples": [id_to_rel[rid] for rid in ids[:2] if rid in id_to_rel],
                }
            )
        return views

    def _format_group_prompt_views(
        self,
        views: Sequence[Dict[str, Any]],
    ) -> str:
        lines: List[str] = []
        for view in views:
            if not isinstance(view, dict):
                continue
            examples = [str(rel).strip() for rel in (view.get("examples") or []) if str(rel).strip()]
            lines.append(
                " | ".join(
                    [
                        f"- {view.get('group_id')}",
                        f"label={view.get('label')}",
                        f"count={len(view.get('ids') or [])}",
                        f"examples={', '.join(examples[:2]) if examples else '-'}",
                    ]
                )
            )
        return "\n".join(lines).strip()

    def _build_duplicate_id_repair_prompt(
        self,
        *,
        node_id: str,
        group_views: Sequence[Dict[str, Any]],
        duplicate_ids: Sequence[str],
        id_to_rel: Dict[str, str],
        pre_errors: Sequence[str],
    ) -> str:
        duplicate_lines: List[str] = []
        for rid in duplicate_ids:
            rid_s = str(rid).strip()
            if not rid_s:
                continue
            current_groups = [
                f"{view.get('group_id')}:{view.get('label')}"
                for view in group_views
                if rid_s in set(view.get("ids") or [])
            ]
            duplicate_lines.append(
                f"- {rid_s} | {id_to_rel.get(rid_s, '-') } | current_groups={', '.join(current_groups) if current_groups else '-'}"
            )
        return "\n".join(
            [
                "You are repairing duplicate relation ID assignments in an existing partition.",
                f"Question: {str(getattr(self, 'question', '') or '').strip()}",
                f"Grouping scope: {str(node_id or '').strip()}",
                "",
                "Current groups:",
                self._format_group_prompt_views(group_views),
                "",
                "Duplicate relation IDs to resolve:",
                "\n".join(duplicate_lines).strip() or "-",
                "",
                "Validation errors:",
                "\n".join(f"- {err}" for err in pre_errors) or "-",
                "",
                "Rules:",
                "- Each listed relation ID must be kept in exactly one existing group_id.",
                "- Do NOT create, remove, rename, or rewrite groups.",
                "- Only decide the single best existing group for each duplicate relation ID.",
                "",
                'Return JSON only with schema: {"keep_assignments":[{"id":"R0001","group_id":"G01"}]}',
            ]
        ).strip()

    def _build_missing_id_repair_prompt(
        self,
        *,
        node_id: str,
        group_views: Sequence[Dict[str, Any]],
        missing_ids: Sequence[str],
        id_to_rel: Dict[str, str],
        item_by_id: Dict[str, Dict[str, Any]],
        pre_errors: Sequence[str],
    ) -> str:
        missing_lines: List[str] = []
        for rid in missing_ids:
            rid_s = str(rid).strip()
            if not rid_s:
                continue
            item = item_by_id.get(rid_s) or {}
            missing_lines.append(
                " | ".join(
                    [
                        f"- {rid_s}",
                        id_to_rel.get(rid_s, "-"),
                        f"src={item.get('src_type_hint') or 'unknown'}",
                        f"dst={item.get('dst_type_hint') or 'unknown'}",
                        f"family={item.get('_family') or 'general'}",
                    ]
                )
            )
        return "\n".join(
            [
                "You are assigning missing relation IDs back into an existing partition.",
                f"Question: {str(getattr(self, 'question', '') or '').strip()}",
                f"Grouping scope: {str(node_id or '').strip()}",
                "",
                "Current groups:",
                self._format_group_prompt_views(group_views),
                "",
                "Missing relation IDs:",
                "\n".join(missing_lines).strip() or "-",
                "",
                "Validation errors:",
                "\n".join(f"- {err}" for err in pre_errors) or "-",
                "",
                "Rules:",
                "- Assign every listed relation ID exactly once.",
                "- Reuse an existing group_id whenever possible.",
                "- You may create at most one new group.",
                "- If you create a new group, its label must be specific and non-generic.",
                "- Do NOT rewrite or rename existing groups.",
                "",
                'Return JSON only with schema: {"assignments":[{"id":"R0001","group_id":"G01"}],"new_group":{"label":"...", "description":"...", "members":["R0002"]}}',
            ]
        ).strip()

    def _build_misc_bucket_split_prompt(
        self,
        *,
        node_id: str,
        group_label: str,
        group_ids: Sequence[str],
        id_to_rel: Dict[str, str],
        item_by_id: Dict[str, Dict[str, Any]],
        pre_errors: Sequence[str],
    ) -> str:
        items = [item_by_id[rid] for rid in group_ids if rid in item_by_id]
        return "\n".join(
            [
                "You are splitting an oversized residual relation bucket into concrete subgroups.",
                f"Question: {str(getattr(self, 'question', '') or '').strip()}",
                f"Grouping scope: {str(node_id or '').strip()}",
                f"Oversized bucket label: {str(group_label or '').strip() or 'Residual'}",
                "",
                "Rules:",
                "- Use ONLY the provided relation IDs.",
                "- Every relation ID must appear exactly once.",
                "- Return 2 to 4 groups when feasible.",
                "- Do NOT use Misc / Other / General / Residual / Unresolved as a group label.",
                "- Prefer concrete operational labels.",
                "",
                "Bucket items:",
                self._format_relation_items_for_prompt(items),
                "",
                "Validation errors:",
                "\n".join(f"- {err}" for err in pre_errors) or "-",
                "",
                'Return JSON only with schema: {"groups":[{"label":"...", "description":"...", "members":["R0001","R0002"]}]}',
            ]
        ).strip()

    def _build_relation_grouping_top_init_prompt(
        self,
        *,
        node_id: str,
        items: Sequence[Dict[str, Any]],
        min_groups: Optional[int] = None,
        max_groups: Optional[int] = None,
    ) -> str:
        return self._build_bucket_discovery_prompt(
            node_id=node_id,
            items=items,
            min_groups=max(1, int(min_groups if min_groups is not None else getattr(self, "relation_grouping_top_min_groups", 3))),
            max_groups=max(1, int(max_groups if max_groups is not None else getattr(self, "relation_grouping_top_max_groups", 6))),
            stage_kind="bucket_discovery",
        )

    def _build_relation_grouping_chunk_assign_prompt(
        self,
        *,
        node_id: str,
        category_states: Sequence[Dict[str, Any]],
        items: Sequence[Dict[str, Any]],
    ) -> str:
        new_group_cap = max(1, int(getattr(self, "relation_grouping_chunk_new_group_cap", 2)))
        return "\n".join(
            [
                "You are a strict JSON classifier for graph relations.",
                f"Question: {str(getattr(self, 'question', '') or '').strip()}",
                f"Grouping scope: {str(node_id or '').strip()}",
                "Task: assign this batch of relations to the existing categories, or create a small number of new categories if no existing category fits.",
                "",
                "Existing category summaries:",
                self._format_category_summaries_for_prompt(category_states),
                "",
                "Relation items in this batch:",
                self._format_relation_items_for_prompt(items),
                "",
                "Hard constraints:",
                "- Use ONLY the provided relation IDs in members.",
                "- Every relation ID must appear exactly once.",
                "- Reuse existing category_ids whenever possible.",
                f"- Create at most {new_group_cap} new categories in this batch.",
                "- Do NOT rewrite the existing categories.",
                "- New categories must include a short label and a short description.",
                "",
                'Return JSON only with schema: {"existing_assignments":[{"category_id":"grp_01","members":["R0001"]}],"new_groups":[{"label":"...", "description":"...", "members":["R0002"]}]}',
            ]
        ).strip()

    def _build_relation_grouping_consolidate_prompt(
        self,
        *,
        node_id: str,
        category_states: Sequence[Dict[str, Any]],
    ) -> str:
        return "\n".join(
            [
                "You are a strict JSON classifier for graph relations.",
                f"Question: {str(getattr(self, 'question', '') or '').strip()}",
                f"Grouping scope: {str(node_id or '').strip()}",
                "Task: merge or rename the existing categories into a small final set of top-level categories.",
                "",
                "Current category summaries:",
                self._format_category_summaries_for_prompt(category_states),
                "",
                "Hard constraints:",
                "- Use ONLY the provided category_ids in member_category_ids.",
                "- Every provided category_id must appear exactly once.",
                "- Return 3 to 6 final groups when feasible.",
                "- Keep labels compact and descriptions short.",
                "",
                'Return JSON only with schema: {"groups":[{"label":"...", "description":"...", "member_category_ids":["grp_01","grp_02"]}]}',
            ]
        ).strip()

    def _build_residual_bucket_discovery_prompt(
        self,
        *,
        node_id: str,
        items: Sequence[Dict[str, Any]],
        min_groups: int,
        max_groups: int,
        parent_label: str = "",
    ) -> str:
        return self._build_bucket_discovery_prompt(
            node_id=node_id,
            items=items,
            min_groups=min_groups,
            max_groups=max_groups,
            stage_kind="residual_split",
            parent_label=parent_label,
        )

    def _tokenize_grouping_text(self, raw: Any) -> Set[str]:
        txt = str(raw or "").strip().lower()
        if not txt:
            return set()
        tokens = re.findall(r"[a-z0-9]+", txt.replace(".", " ").replace("_", " "))
        stopwords = {
            "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
            "group", "groups", "id", "ids", "in", "into", "is", "it", "of",
            "on", "or", "relation", "relations", "that", "the", "their",
            "these", "this", "to", "use", "with",
            "base", "common", "freebase", "kg", "object", "topic", "type",
        }
        return {tok for tok in tokens if tok and tok not in stopwords}

    def _token_overlap_score(self, lhs: Set[str], rhs: Set[str]) -> float:
        if not lhs or not rhs:
            return 0.0
        inter = len(lhs & rhs)
        denom = max(1, min(len(lhs), len(rhs)))
        return float(inter) / float(denom)

    def _token_jaccard_score(self, lhs: Set[str], rhs: Set[str]) -> float:
        if not lhs or not rhs:
            return 0.0
        union = lhs | rhs
        if not union:
            return 0.0
        return float(len(lhs & rhs)) / float(len(union))

    def _relation_segments(self, rel: Any) -> List[str]:
        return [part for part in str(rel or "").strip().lower().split(".") if part]

    def _last_segment_tokens(self, rel: Any) -> Set[str]:
        parts = self._relation_segments(rel)
        if not parts:
            return set()
        return self._tokenize_grouping_text(parts[-1])

    def _namespace_prefix_match_score(self, rel: Any, anchor_rel: Any) -> float:
        lhs = self._relation_segments(rel)
        rhs = self._relation_segments(anchor_rel)
        if not lhs or not rhs:
            return 0.0
        score = 0.0
        if lhs[:1] == rhs[:1]:
            score += 0.4
        if len(lhs) >= 2 and len(rhs) >= 2 and lhs[:2] == rhs[:2]:
            score += 0.6
        if len(lhs) >= 3 and len(rhs) >= 3 and lhs[:3] == rhs[:3]:
            score += 0.2
        return score

    def _relation_path_shape_similarity(self, rel: Any, anchor_rel: Any) -> float:
        lhs = self._relation_segments(rel)
        rhs = self._relation_segments(anchor_rel)
        if not lhs or not rhs:
            return 0.0
        seg_match = 1.0 if len(lhs) == len(rhs) else 0.0
        tail_match = self._token_overlap_score(self._last_segment_tokens(rel), self._last_segment_tokens(anchor_rel))
        mid_match = 0.0
        if len(lhs) >= 2 and len(rhs) >= 2:
            mid_match = 1.0 if lhs[-2] == rhs[-2] else 0.0
        return 0.45 * seg_match + 0.35 * tail_match + 0.20 * mid_match

    def _is_weak_namespace_relation(self, rel: Any) -> bool:
        rel_s = str(rel or "").strip().lower()
        return rel_s.startswith("user.") or rel_s.startswith("base.")

    def _relation_information_score(self, rel: Any) -> float:
        rel_s = str(rel or "").strip()
        tokens = self._tokenize_grouping_text(rel_s)
        score = float(len(tokens))
        score += 0.25 * float(len(self._relation_segments(rel_s)))
        if not self._is_weak_namespace_relation(rel_s):
            score += 0.75
        return score

    def _bucket_spec_similarity_score(
        self,
        source_spec: Dict[str, Any],
        target_spec: Dict[str, Any],
        *,
        id_to_rel: Dict[str, str],
    ) -> float:
        source_anchor_tokens: Set[str] = set()
        target_anchor_tokens: Set[str] = set()
        prefix_scores: List[float] = []
        for source_id in self._normalize_grouping_ids(source_spec.get("anchor_ids") or []):
            source_rel = str(id_to_rel.get(source_id) or "").strip()
            source_anchor_tokens.update(self._tokenize_grouping_text(source_rel))
            for target_id in self._normalize_grouping_ids(target_spec.get("anchor_ids") or []):
                target_rel = str(id_to_rel.get(target_id) or "").strip()
                if target_rel:
                    target_anchor_tokens.update(self._tokenize_grouping_text(target_rel))
                    prefix_scores.append(self._namespace_prefix_match_score(source_rel, target_rel))
        label_overlap = self._token_overlap_score(
            self._tokenize_grouping_text(
                f"{str(source_spec.get('label') or '').strip()} {str(source_spec.get('description') or '').strip()}"
            ),
            self._tokenize_grouping_text(
                f"{str(target_spec.get('label') or '').strip()} {str(target_spec.get('description') or '').strip()}"
            ),
        )
        anchor_overlap = self._token_jaccard_score(source_anchor_tokens, target_anchor_tokens)
        prefix_overlap = max(prefix_scores or [0.0])
        return (2.0 * anchor_overlap) + (1.5 * prefix_overlap) + (1.0 * label_overlap)

    def _select_diverse_anchor_ids(
        self,
        *,
        candidate_ids: Sequence[str],
        id_to_rel: Dict[str, str],
        blocked_tokens: Optional[Set[str]] = None,
        max_anchors: int = 3,
    ) -> Tuple[List[str], List[str]]:
        blocked = set(blocked_tokens or set())
        deduped: List[str] = []
        dropped: List[str] = []
        seen_ids: Set[str] = set()
        candidates = []
        for rid in candidate_ids or []:
            rid_s = str(rid).strip()
            rel_s = str(id_to_rel.get(rid_s) or "").strip()
            if not rid_s or not rel_s or rid_s in seen_ids:
                continue
            seen_ids.add(rid_s)
            candidates.append((self._relation_information_score(rel_s), rid_s, rel_s))
        candidates.sort(key=lambda rec: (rec[0], rec[2], rec[1]), reverse=True)
        kept_token_sets: List[Set[str]] = []
        kept_prefixes: List[Tuple[str, str]] = []
        for _info_score, rid_s, rel_s in candidates:
            rel_tokens = self._tokenize_grouping_text(rel_s)
            rel_prefix = tuple(self._relation_segments(rel_s)[:2])
            if rel_tokens and blocked and self._token_jaccard_score(rel_tokens, blocked) > 0.7:
                dropped.append(rid_s)
                continue
            too_similar = False
            for kept_tokens, kept_prefix in zip(kept_token_sets, kept_prefixes):
                if rel_prefix and kept_prefix and rel_prefix == kept_prefix and self._token_jaccard_score(rel_tokens, kept_tokens) > 0.7:
                    too_similar = True
                    break
            if too_similar:
                dropped.append(rid_s)
                continue
            deduped.append(rid_s)
            kept_token_sets.append(rel_tokens)
            kept_prefixes.append(rel_prefix)
            if len(deduped) >= max(1, int(max_anchors)):
                break
        if not deduped and candidates:
            deduped = [str(candidates[0][1]).strip()]
        return deduped[:max(1, int(max_anchors))], dropped

    def _diversify_bucket_specs(
        self,
        specs: Sequence[Dict[str, Any]],
        *,
        id_to_rel: Dict[str, str],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        diversified: List[Dict[str, Any]] = [copy.deepcopy(spec) for spec in specs or [] if isinstance(spec, dict)]
        if not diversified:
            return [], {
                "anchor_diversification_applied": False,
                "anchor_replaced": [],
                "anchor_dropped": [],
                "sibling_anchor_overlap_summary": [],
            }
        applied = False
        replaced: List[Dict[str, Any]] = []
        dropped_records: List[Dict[str, Any]] = []
        candidate_map: Dict[str, List[str]] = {}
        for spec in diversified:
            bucket_id = str(spec.get("bucket_id") or "").strip()
            candidate_ids = self._normalize_grouping_ids(
                list(spec.get("anchor_ids") or []) + list(spec.get("hint_member_ids") or [])
            )
            candidate_map[bucket_id] = candidate_ids
            selected, dropped = self._select_diverse_anchor_ids(candidate_ids=candidate_ids, id_to_rel=id_to_rel, max_anchors=3)
            old_anchor_ids = self._normalize_grouping_ids(spec.get("anchor_ids") or [])
            spec["anchor_ids"] = selected
            if selected != old_anchor_ids:
                applied = True
                replaced.append(
                    {
                        "bucket_id": bucket_id,
                        "from": old_anchor_ids[:3],
                        "to": list(selected),
                        "reason": "intra_bucket_diversification",
                    }
                )
            if dropped:
                dropped_records.append({"bucket_id": bucket_id, "dropped_anchor_ids": list(dropped)})
        summary: List[Dict[str, Any]] = []
        for idx, spec in enumerate(diversified):
            bucket_id = str(spec.get("bucket_id") or "").strip()
            anchor_ids = self._normalize_grouping_ids(spec.get("anchor_ids") or [])
            anchor_tokens = set()
            for rid in anchor_ids:
                anchor_tokens.update(self._tokenize_grouping_text(id_to_rel.get(rid)))
            max_jaccard = 0.0
            max_other_id = ""
            for other_idx, other_spec in enumerate(diversified):
                if other_idx == idx:
                    continue
                other_bucket_id = str(other_spec.get("bucket_id") or "").strip()
                other_tokens = set()
                for rid in self._normalize_grouping_ids(other_spec.get("anchor_ids") or []):
                    other_tokens.update(self._tokenize_grouping_text(id_to_rel.get(rid)))
                jaccard = self._token_jaccard_score(anchor_tokens, other_tokens)
                if jaccard > max_jaccard:
                    max_jaccard = jaccard
                    max_other_id = other_bucket_id
            summary.append(
                {
                    "bucket_id": bucket_id,
                    "max_anchor_jaccard": float(max_jaccard),
                    "overlap_bucket_id": max_other_id,
                }
            )
        threshold = float(getattr(self, "relation_grouping_anchor_overlap_penalty_threshold", 0.55))
        for idx, spec in enumerate(diversified):
            bucket_id = str(spec.get("bucket_id") or "").strip()
            sibling_overlap = next((rec for rec in summary if rec.get("bucket_id") == bucket_id), {})
            if float(sibling_overlap.get("max_anchor_jaccard") or 0.0) <= threshold:
                continue
            other_bucket_id = str(sibling_overlap.get("overlap_bucket_id") or "").strip()
            other_spec = next(
                (rec for rec in diversified if str(rec.get("bucket_id") or "").strip() == other_bucket_id),
                None,
            )
            if not isinstance(other_spec, dict):
                continue
            blocked_tokens: Set[str] = set()
            for rid in self._normalize_grouping_ids(other_spec.get("anchor_ids") or []):
                blocked_tokens.update(self._tokenize_grouping_text(id_to_rel.get(rid)))
            selected, dropped = self._select_diverse_anchor_ids(
                candidate_ids=candidate_map.get(bucket_id) or list(spec.get("anchor_ids") or []),
                id_to_rel=id_to_rel,
                blocked_tokens=blocked_tokens,
                max_anchors=3,
            )
            old_anchor_ids = self._normalize_grouping_ids(spec.get("anchor_ids") or [])
            if selected and selected != old_anchor_ids:
                spec["anchor_ids"] = selected
                applied = True
                replaced.append(
                    {
                        "bucket_id": bucket_id,
                        "from": old_anchor_ids[:3],
                        "to": list(selected),
                        "reason": f"sibling_diversification:{other_bucket_id}",
                    }
                )
            if dropped:
                dropped_records.append({"bucket_id": bucket_id, "dropped_anchor_ids": list(dropped)})
        return diversified, {
            "anchor_diversification_applied": bool(applied),
            "anchor_replaced": replaced[:24],
            "anchor_dropped": dropped_records[:24],
            "sibling_anchor_overlap_summary": summary[:24],
        }

    def _compress_bucket_specs(
        self,
        specs: Sequence[Dict[str, Any]],
        *,
        max_groups: int,
        id_to_rel: Dict[str, str],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        compressed: List[Dict[str, Any]] = [copy.deepcopy(spec) for spec in specs or [] if isinstance(spec, dict)]
        max_allowed = max(1, int(max_groups or 1))
        if len(compressed) <= max_allowed:
            return compressed, {
                "bucket_compression_applied": False,
                "compressed_bucket_pairs": [],
                "compressed_into_residual_count": 0,
            }
        applied = False
        pairs: List[Dict[str, Any]] = []
        into_residual = 0
        threshold = float(getattr(self, "relation_grouping_bucket_compression_min_neighbor_score", 0.2))
        while len(compressed) > max_allowed:
            compressed.sort(
                key=lambda spec: (
                    int(spec.get("member_count_before") or 0) + len(self._normalize_grouping_ids(spec.get("anchor_ids") or [])),
                    self._relation_information_score(
                        " ".join(
                            str(id_to_rel.get(rid) or "").strip()
                            for rid in self._normalize_grouping_ids(spec.get("anchor_ids") or [])
                        )
                    ),
                    str(spec.get("label") or "").strip(),
                )
            )
            source = compressed.pop(0)
            applied = True
            if not compressed:
                into_residual += 1
                break
            best_idx = -1
            best_score = -1.0
            for idx, target in enumerate(compressed):
                score = self._bucket_spec_similarity_score(source, target, id_to_rel=id_to_rel)
                if score > best_score:
                    best_idx = idx
                    best_score = score
            if best_idx < 0 or best_score < threshold:
                into_residual += 1
                continue
            target = compressed[best_idx]
            merged_candidates = self._normalize_grouping_ids(
                list(target.get("anchor_ids") or [])
                + list(source.get("anchor_ids") or [])
                + list(target.get("hint_member_ids") or [])
                + list(source.get("hint_member_ids") or [])
            )
            target["hint_member_ids"] = self._normalize_grouping_ids(
                list(target.get("hint_member_ids") or [])
                + list(source.get("hint_member_ids") or [])
                + list(source.get("anchor_ids") or [])
            )
            target["anchor_ids"] = merged_candidates[:3]
            target["negative_cues"] = self._normalize_grouping_ids(
                list(target.get("negative_cues") or []) + list(source.get("negative_cues") or [])
            )[:4]
            pairs.append(
                {
                    "from_bucket_id": str(source.get("bucket_id") or "").strip(),
                    "to_bucket_id": str(target.get("bucket_id") or "").strip(),
                    "score": float(best_score),
                }
            )
        for spec in compressed:
            spec["_bucket_compression_applied"] = bool(applied)
            spec["_compressed_bucket_pairs"] = copy.deepcopy(pairs[:24])
            spec["_compressed_into_residual_count"] = int(into_residual)
        return compressed, {
            "bucket_compression_applied": bool(applied),
            "compressed_bucket_pairs": pairs[:24],
            "compressed_into_residual_count": int(into_residual),
        }

    def _parse_grouping_json_value(self, raw: Any) -> Optional[Any]:
        if isinstance(raw, (dict, list)):
            return raw
        txt = str(raw or "").strip()
        if not txt:
            return None
        candidates = []
        for cand in (
            txt,
            _strip_md_code_fences(txt),
            _preclean_action_text(txt),
            _heal_action_json_braces(_preclean_action_text(txt)),
        ):
            cand_s = str(cand or "").strip()
            if cand_s and cand_s not in candidates:
                candidates.append(cand_s)
        json_block = _extract_json_block(txt)
        if json_block and json_block not in candidates:
            candidates.append(json_block)
        for cand in candidates:
            try:
                parsed = safe_json_loads(cand)
            except Exception:
                parsed = None
            if isinstance(parsed, (dict, list)):
                return parsed
        for cand in candidates:
            stripped = str(cand or "").strip()
            if not stripped:
                continue
            start = stripped.find("[")
            end = stripped.rfind("]")
            if start >= 0 and end > start:
                blk = stripped[start : end + 1]
                try:
                    parsed = safe_json_loads(blk)
                except Exception:
                    parsed = None
                if isinstance(parsed, list):
                    return parsed
        return None

    def _sanitize_bucket_label_from_anchor_ids(
        self,
        *,
        anchor_ids: Sequence[str],
        id_to_rel: Dict[str, str],
    ) -> str:
        ordered_tokens: List[str] = []
        seen: Set[str] = set()
        for rid in anchor_ids or []:
            rel = str(id_to_rel.get(str(rid).strip()) or "").strip()
            if not rel:
                continue
            for tok in rel.replace(".", " ").replace("_", " ").split():
                tok_s = tok.strip().lower()
                if not tok_s or tok_s in seen:
                    continue
                token_set = self._tokenize_grouping_text(tok_s)
                if not token_set:
                    continue
                seen.add(tok_s)
                ordered_tokens.append(tok_s)
                if len(ordered_tokens) >= 3:
                    break
            if len(ordered_tokens) >= 3:
                break
        if not ordered_tokens:
            return ""
        return " ".join(tok.capitalize() for tok in ordered_tokens[:3]) + " Relations"

    def _relation_prefix_score(self, rel: str, anchor_rel: str) -> float:
        lhs = [part for part in str(rel or "").strip().lower().split(".") if part]
        rhs = [part for part in str(anchor_rel or "").strip().lower().split(".") if part]
        if not lhs or not rhs:
            return 0.0
        shared = 0
        for lpart, rpart in zip(lhs, rhs):
            if lpart != rpart:
                break
            shared += 1
        return float(shared) / float(max(1, min(len(lhs), len(rhs))))

    def _parse_bucket_specs(
        self,
        raw: Any,
        *,
        valid_ids: Set[str],
        id_to_rel: Optional[Dict[str, str]] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        obj = self._parse_grouping_json_value(raw)
        parse_shape = ""
        if isinstance(obj, list):
            parse_shape = "array"
            buckets_raw = obj
        elif isinstance(obj, dict):
            parse_shape = "object"
            buckets_raw = obj.get("buckets")
            if not isinstance(buckets_raw, list):
                buckets_raw = obj.get("groups")
        else:
            buckets_raw = None
        if not isinstance(buckets_raw, list):
            return None
        out: List[Dict[str, Any]] = []
        rel_map = id_to_rel if isinstance(id_to_rel, dict) else {}
        for idx, rec in enumerate(buckets_raw, 1):
            if not isinstance(rec, dict):
                continue
            bucket_id = str(rec.get("bucket_id") or rec.get("group_id") or f"B{idx:02d}").strip() or f"B{idx:02d}"
            label_raw = str(rec.get("label") or "").strip() or f"Bucket {idx}"
            description = str(rec.get("description") or "").strip() or label_raw
            anchors_raw = rec.get("anchors")
            if not isinstance(anchors_raw, list):
                anchors_raw = rec.get("anchor_ids")
            if not isinstance(anchors_raw, list):
                anchors_raw = rec.get("seed_members")
            if not isinstance(anchors_raw, list):
                anchors_raw = rec.get("members")
            anchor_ids_all = self._normalize_grouping_ids([rid for rid in (anchors_raw or []) if str(rid).strip() in valid_ids])
            anchor_clip_count = max(0, len(anchor_ids_all) - 3)
            anchor_ids = anchor_ids_all[:3]
            hint_member_ids = self._normalize_grouping_ids([rid for rid in (rec.get("members") or []) if str(rid).strip() in valid_ids])
            negative_cues = [
                str(x).strip()
                for x in (rec.get("negative_cues") or rec.get("negative_hints") or [])
                if str(x).strip()
            ][:4]
            label = label_raw
            sanitized_from = ""
            if _is_generic_group_label(label):
                sanitized = self._sanitize_bucket_label_from_anchor_ids(anchor_ids=anchor_ids, id_to_rel=rel_map)
                if sanitized:
                    sanitized_from = label
                    label = sanitized
                    if not description or _is_generic_group_label(description):
                        description = label
            out.append(
                {
                    "bucket_id": bucket_id,
                    "label": label,
                    "description": description,
                    "anchor_ids": anchor_ids,
                    "negative_cues": negative_cues,
                    "hint_member_ids": hint_member_ids,
                    "_parse_shape": parse_shape,
                    "_anchor_clip_count": int(anchor_clip_count),
                    "_sanitized_label_from": sanitized_from,
                }
            )
        return out

    def _validate_bucket_specs(
        self,
        specs: Sequence[Dict[str, Any]],
        *,
        valid_ids: Sequence[str],
        min_groups: int,
        max_groups: int,
        allow_under_min: bool = False,
    ) -> List[str]:
        valid = set(self._normalize_grouping_ids(valid_ids))
        groups = [spec for spec in specs or [] if isinstance(spec, dict)]
        errs: List[str] = []
        if len(groups) < max(1, int(min_groups)) and not bool(allow_under_min):
            errs.append(f"too_few_buckets:{len(groups)}<{int(min_groups)}")
        if len(groups) > max(1, int(max_groups)):
            errs.append(f"too_many_buckets:{len(groups)}>{int(max_groups)}")
        seen_ids: Set[str] = set()
        seen_labels: Set[str] = set()
        for idx, spec in enumerate(groups, 1):
            bucket_id = str(spec.get("bucket_id") or "").strip()
            label = str(spec.get("label") or "").strip()
            if not bucket_id:
                errs.append(f"missing_bucket_id:{idx}")
            elif bucket_id in seen_ids:
                errs.append(f"duplicate_bucket_id:{bucket_id}")
            else:
                seen_ids.add(bucket_id)
            if _is_generic_group_label(label):
                errs.append(f"generic_bucket_label:{label or idx}")
            elif label.lower() in seen_labels:
                errs.append(f"duplicate_bucket_label:{label}")
            else:
                seen_labels.add(label.lower())
            anchors = self._normalize_grouping_ids(spec.get("anchor_ids") or [])
            if not anchors:
                errs.append(f"missing_anchors:{bucket_id or idx}")
            for rid in anchors:
                if rid not in valid:
                    errs.append(f"invalid_anchor_id:{bucket_id or idx}:{rid}")
        return errs

    def _build_bucket_category_state(
        self,
        *,
        temp_id: str,
        spec: Dict[str, Any],
        id_to_rel: Dict[str, str],
        item_by_id: Dict[str, Dict[str, Any]],
        unresolved: bool = False,
    ) -> Dict[str, Any]:
        anchor_ids = self._normalize_grouping_ids(spec.get("anchor_ids") or [])
        hint_member_ids = self._normalize_grouping_ids(spec.get("hint_member_ids") or [])
        state = self._build_incremental_category_state(
            temp_id=temp_id,
            label=str(spec.get("label") or "").strip() or temp_id,
            description=str(spec.get("description") or "").strip() or str(spec.get("label") or "").strip() or temp_id,
            member_ids=[],
            id_to_rel=id_to_rel,
            unresolved=unresolved,
        )
        anchor_rels = [id_to_rel[rid] for rid in anchor_ids if rid in id_to_rel][:3]
        state["anchor_ids"] = list(anchor_ids)
        state["anchor_relations"] = list(anchor_rels)
        state["hint_member_ids"] = list(hint_member_ids)
        state["negative_cues"] = [str(x).strip() for x in (spec.get("negative_cues") or []) if str(x).strip()][:4]
        state["_bucket_tokens"] = self._tokenize_grouping_text(f"{state['label']} {state['description']}")
        state["_anchor_token_sets"] = [self._tokenize_grouping_text(rel) for rel in anchor_rels]
        state["_negative_token_sets"] = [self._tokenize_grouping_text(cue) for cue in (state.get("negative_cues") or [])]
        state["_anchor_src_types"] = {
            str((item_by_id.get(rid) or {}).get("src_type_hint") or "").strip()
            for rid in anchor_ids
            if str((item_by_id.get(rid) or {}).get("src_type_hint") or "").strip()
        }
        state["_anchor_dst_types"] = {
            str((item_by_id.get(rid) or {}).get("dst_type_hint") or "").strip()
            for rid in anchor_ids
            if str((item_by_id.get(rid) or {}).get("dst_type_hint") or "").strip()
        }
        if anchor_rels:
            state["example_relations"] = list(anchor_rels[:2])
        return state

    def _prepare_bucket_specs_for_assignment(
        self,
        specs: Sequence[Dict[str, Any]],
        *,
        id_to_rel: Dict[str, str],
        max_groups: int,
    ) -> List[Dict[str, Any]]:
        diversified, diversity_meta = self._diversify_bucket_specs(specs, id_to_rel=id_to_rel)
        compressed, compression_meta = self._compress_bucket_specs(
            diversified,
            max_groups=max_groups,
            id_to_rel=id_to_rel,
        )
        prepared = [copy.deepcopy(spec) for spec in compressed if isinstance(spec, dict)]
        for spec in prepared:
            spec["_anchor_diversification_applied"] = bool(diversity_meta.get("anchor_diversification_applied"))
            spec["_anchor_replaced"] = copy.deepcopy(diversity_meta.get("anchor_replaced") or [])
            spec["_anchor_dropped"] = copy.deepcopy(diversity_meta.get("anchor_dropped") or [])
            spec["_sibling_anchor_overlap_summary"] = copy.deepcopy(diversity_meta.get("sibling_anchor_overlap_summary") or [])
            spec["_bucket_compression_applied"] = bool(compression_meta.get("bucket_compression_applied"))
            spec["_compressed_bucket_pairs"] = copy.deepcopy(compression_meta.get("compressed_bucket_pairs") or [])
            spec["_compressed_into_residual_count"] = int(compression_meta.get("compressed_into_residual_count") or 0)
        return prepared

    def _parse_and_prepare_bucket_specs(
        self,
        raw: Any,
        *,
        valid_ids: Set[str],
        id_to_rel: Dict[str, str],
        max_groups: int,
    ) -> Optional[List[Dict[str, Any]]]:
        parsed = self._parse_bucket_specs(
            raw,
            valid_ids=valid_ids,
            id_to_rel=id_to_rel,
        )
        if parsed is None:
            return None
        return self._prepare_bucket_specs_for_assignment(
            parsed,
            id_to_rel=id_to_rel,
            max_groups=max_groups,
        )

    def _build_bucket_overlap_summary(
        self,
        category_states: Sequence[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        threshold = float(getattr(self, "relation_grouping_anchor_overlap_penalty_threshold", 0.55))
        multiplier = float(getattr(self, "relation_grouping_anchor_overlap_penalty_multiplier", 0.25))
        token_freq: Dict[str, int] = collections.Counter()
        anchor_union_by_bucket: Dict[str, Set[str]] = {}
        for state in category_states or []:
            if not isinstance(state, dict):
                continue
            bucket_id = str(state.get("temp_id") or "").strip()
            if not bucket_id:
                continue
            anchor_union: Set[str] = set()
            for token_set in (state.get("_anchor_token_sets") or []):
                if isinstance(token_set, set):
                    anchor_union.update(token_set)
                else:
                    anchor_union.update(set(token_set or []))
            anchor_union_by_bucket[bucket_id] = anchor_union
            for tok in anchor_union:
                token_freq[tok] += 1
        overlap_summary: Dict[str, Dict[str, Any]] = {}
        for state in category_states or []:
            if not isinstance(state, dict):
                continue
            bucket_id = str(state.get("temp_id") or "").strip()
            if not bucket_id:
                continue
            anchor_union = set(anchor_union_by_bucket.get(bucket_id) or set())
            unique_tokens = {tok for tok in anchor_union if token_freq.get(tok, 0) == 1}
            shared_tokens = {tok for tok in anchor_union if token_freq.get(tok, 0) > 1}
            overlaps: List[Tuple[float, str]] = []
            for other_id, other_union in anchor_union_by_bucket.items():
                if other_id == bucket_id:
                    continue
                union = anchor_union | other_union
                if not union:
                    continue
                jaccard = float(len(anchor_union & other_union)) / float(len(union))
                if jaccard > 0.0:
                    overlaps.append((jaccard, other_id))
            overlaps.sort(reverse=True)
            max_overlap = float(overlaps[0][0]) if overlaps else 0.0
            state["_unique_anchor_tokens"] = unique_tokens
            state["_shared_anchor_tokens"] = shared_tokens
            state["_shared_anchor_multiplier"] = multiplier if max_overlap > threshold else 1.0
            state["_bucket_overlap_max"] = max_overlap
            state["_weak_split_candidate"] = bool(max_overlap > threshold)
            overlap_summary[bucket_id] = {
                "bucket_id": bucket_id,
                "max_anchor_jaccard": max_overlap,
                "high_overlap": bool(max_overlap > threshold),
                "overlap_bucket_ids": [other_id for _score, other_id in overlaps[:3]],
                "unique_anchor_token_count": len(unique_tokens),
                "shared_anchor_token_count": len(shared_tokens),
            }
        return overlap_summary

    def _score_bucket_fit(
        self,
        item: Dict[str, Any],
        state: Dict[str, Any],
        *,
        question_tokens: Optional[Set[str]] = None,
    ) -> Tuple[float, Dict[str, Any]]:
        rel_tokens = self._tokenize_grouping_text(item.get("relation"))
        bucket_tokens = set(state.get("_bucket_tokens") or [])
        anchor_sets = [set(x or []) for x in (state.get("_anchor_token_sets") or [])]
        negative_sets = [set(x or []) for x in (state.get("_negative_token_sets") or [])]
        unique_anchor_tokens = set(state.get("_unique_anchor_tokens") or set())
        shared_anchor_tokens = set(state.get("_shared_anchor_tokens") or set())
        shared_multiplier = float(state.get("_shared_anchor_multiplier") or 1.0)
        lexical = self._token_overlap_score(rel_tokens, bucket_tokens)
        unique_anchor = self._token_overlap_score(rel_tokens, unique_anchor_tokens)
        shared_anchor = self._token_overlap_score(rel_tokens, shared_anchor_tokens)
        rel_name = str(item.get("relation") or "").strip()
        anchor_rels = [str(rel).strip() for rel in (state.get("anchor_relations") or []) if str(rel).strip()]
        namespace_prefix_match = max((self._namespace_prefix_match_score(rel_name, anchor_rel) for anchor_rel in anchor_rels), default=0.0)
        path_shape_match = max((self._relation_path_shape_similarity(rel_name, anchor_rel) for anchor_rel in anchor_rels), default=0.0)
        qmatch = self._token_overlap_score(set(question_tokens or set()), bucket_tokens)
        src_hint = str(item.get("src_type_hint") or "").strip()
        dst_hint = str(item.get("dst_type_hint") or "").strip()
        type_match = 0.0
        if src_hint and src_hint in set(state.get("_anchor_src_types") or set()):
            type_match += 0.5
        if dst_hint and dst_hint in set(state.get("_anchor_dst_types") or set()):
            type_match += 0.5
        negative = max((self._token_overlap_score(rel_tokens, toks) for toks in negative_sets if toks), default=0.0)
        hinted = 1.0 if str(item.get("id") or "").strip() in set(state.get("hint_member_ids") or []) else 0.0
        weak_namespace_penalty = 0.0
        if self._is_weak_namespace_relation(rel_name):
            weak_namespace_penalty += 0.35
        if any(self._is_weak_namespace_relation(anchor_rel) for anchor_rel in anchor_rels):
            weak_namespace_penalty += 0.10
        unique_hits = sorted(rel_tokens & unique_anchor_tokens)
        shared_hits = sorted(rel_tokens & shared_anchor_tokens)
        namespace_prefix_hits = [
            ".".join(self._relation_segments(anchor_rel)[:2])
            for anchor_rel in anchor_rels
            if self._namespace_prefix_match_score(rel_name, anchor_rel) > 0.0
        ][:3]
        path_shape_hits = [anchor_rel for anchor_rel in anchor_rels if self._relation_path_shape_similarity(rel_name, anchor_rel) >= 0.5][:3]
        score = (
            3.0 * hinted
            + 2.5 * unique_anchor
            + 0.6 * shared_anchor * shared_multiplier
            + 1.35 * namespace_prefix_match
            + 0.95 * path_shape_match
            + 0.9 * lexical
            + 0.85 * type_match
            + 0.35 * qmatch
            - 1.0 * negative
            - weak_namespace_penalty
        )
        return score, {
            "hinted": hinted,
            "lexical": lexical,
            "unique_anchor": unique_anchor,
            "shared_anchor": shared_anchor,
            "namespace_prefix": namespace_prefix_match,
            "path_shape": path_shape_match,
            "type": type_match,
            "question": qmatch,
            "negative": negative,
            "weak_namespace_penalty": weak_namespace_penalty,
            "unique_token_hits": unique_hits,
            "shared_token_hits": shared_hits,
            "namespace_prefix_hits": namespace_prefix_hits,
            "path_shape_hits": path_shape_hits,
            "bucket_overlap_max": float(state.get("_bucket_overlap_max") or 0.0),
        }

    def _merge_assignment_into_states(
        self,
        states: Sequence[Dict[str, Any]],
        assignments: Dict[str, List[str]],
        *,
        id_to_rel: Dict[str, str],
    ) -> None:
        state_by_id = {
            str(state.get("temp_id") or "").strip(): state
            for state in states
            if isinstance(state, dict) and str(state.get("temp_id") or "").strip()
        }
        for bucket_id, member_ids in (assignments or {}).items():
            state = state_by_id.get(str(bucket_id or "").strip())
            if not isinstance(state, dict):
                continue
            merged_ids = [str(rid).strip() for rid in (state.get("member_ids") or []) if str(rid).strip()]
            seen = set(merged_ids)
            for rid in member_ids or []:
                rid_s = str(rid).strip()
                if not rid_s or rid_s in seen or rid_s not in id_to_rel:
                    continue
                seen.add(rid_s)
                merged_ids.append(rid_s)
            state["member_ids"] = merged_ids
            state["member_count"] = len(merged_ids)
            examples = list(state.get("anchor_relations") or [])
            for rid in merged_ids:
                rel_s = id_to_rel.get(rid)
                if rel_s and rel_s not in examples:
                    examples.append(rel_s)
            state["example_relations"] = examples[:2]

    def _apply_bucket_assignment_stats(
        self,
        category_states: Sequence[Dict[str, Any]],
        bucket_score_summary: Dict[str, Dict[str, Any]],
        *,
        residual_gain: Optional[int] = None,
    ) -> None:
        summary_map = bucket_score_summary if isinstance(bucket_score_summary, dict) else {}
        for state in category_states or []:
            if not isinstance(state, dict):
                continue
            bucket_id = str(state.get("temp_id") or "").strip()
            rec = summary_map.get(bucket_id) or {}
            state["_avg_assigned_score"] = float(rec.get("avg_assigned_score") or 0.0)
            overlap_rec = rec.get("bucket_overlap_summary") if isinstance(rec.get("bucket_overlap_summary"), dict) else {}
            state["_bucket_overlap_max"] = float(overlap_rec.get("max_anchor_jaccard") or 0.0)
            state["_weak_split_candidate"] = bool(
                state.get("_weak_split_candidate") or bool(overlap_rec.get("high_overlap"))
            )
            if residual_gain is not None:
                state["_residual_rebucket_gain"] = int(residual_gain)

    def _order_member_ids_for_bucket_state(
        self,
        *,
        state: Dict[str, Any],
        member_ids: Sequence[str],
        item_by_id: Dict[str, Dict[str, Any]],
        id_to_rel: Dict[str, str],
    ) -> List[str]:
        question_tokens = self._tokenize_grouping_text(getattr(self, "question", ""))
        ranked: List[Tuple[float, str, str]] = []
        for rid in member_ids or []:
            rid_s = str(rid).strip()
            item = item_by_id.get(rid_s)
            if not rid_s or not isinstance(item, dict):
                continue
            score, _parts = self._score_bucket_fit(item, state, question_tokens=question_tokens)
            ranked.append((float(score), rid_s, str(id_to_rel.get(rid_s) or "").strip()))
        ranked.sort(key=lambda rec: (-rec[0], rec[2], rec[1]))
        return [rid for _score, rid, _rel in ranked]

    def _rank_relation_ids_for_page(
        self,
        *,
        member_ids: Sequence[str],
        label: str,
        description: str,
        anchor_ids: Sequence[str],
        negative_cues: Sequence[str],
        item_by_id: Optional[Dict[str, Dict[str, Any]]],
        id_to_rel: Dict[str, str],
    ) -> List[str]:
        rel_map = item_by_id if isinstance(item_by_id, dict) else {}
        pseudo_state = self._build_bucket_category_state(
            temp_id="page_rank",
            spec={
                "label": str(label or "").strip() or "Group",
                "description": str(description or "").strip() or str(label or "").strip() or "Group",
                "anchor_ids": list(anchor_ids or []),
                "negative_cues": list(negative_cues or []),
            },
            id_to_rel=id_to_rel,
            item_by_id=rel_map,
        )
        ranked = self._order_member_ids_for_bucket_state(
            state=pseudo_state,
            member_ids=member_ids,
            item_by_id=rel_map,
            id_to_rel=id_to_rel,
        )
        if ranked:
            return ranked
        fallback = [str(rid).strip() for rid in member_ids if str(rid).strip() in id_to_rel]
        fallback.sort(key=lambda rid: (str(id_to_rel.get(rid) or "").strip(), rid))
        return fallback

    def _page_mode_reason_for_spec(
        self,
        *,
        label: str,
        member_count: int,
        leaf_budget: int,
        spec: Dict[str, Any],
        split_meta: Optional[Dict[str, Any]],
    ) -> str:
        if bool(spec.get("_force_page")):
            return "rule_leaf_over_budget"
        label_l = str(label or "").strip().lower()
        if "unresolved" in label_l:
            return "unresolved_bucket"
        if isinstance(split_meta, dict):
            skip_reason = str(split_meta.get("child_split_skip_reason") or "").strip()
            if skip_reason in {
                "parent_unresolved_ratio_high",
                "child_parent_avg_top_score_low",
                "weak_bucket_overlap",
                "child_split_similarity_blocked",
                "child_split_residual_blocked",
            }:
                return skip_reason
        if bool(spec.get("_weak_split_candidate")):
            return "weak_bucket_overlap"
        if float(spec.get("_bucket_overlap_max") or 0.0) > float(getattr(self, "relation_grouping_child_split_similarity_gate_threshold", 0.55)):
            return "child_split_similarity_blocked"
        if float(spec.get("_avg_assigned_score") or 0.0) < float(getattr(self, "relation_grouping_child_split_min_avg_score", 2.1)):
            return "child_parent_avg_top_score_low"
        if int(member_count) > int(2 * max(1, int(leaf_budget))):
            return "oversized_low_yield_leaf"
        return ""

    def _should_use_paged_mode_for_spec(
        self,
        *,
        label: str,
        member_count: int,
        leaf_budget: int,
        spec: Dict[str, Any],
        split_meta: Optional[Dict[str, Any]],
    ) -> bool:
        if int(member_count) <= max(1, int(leaf_budget)):
            return False
        return bool(
            self._page_mode_reason_for_spec(
                label=label,
                member_count=member_count,
                leaf_budget=leaf_budget,
                spec=spec,
                split_meta=split_meta,
            )
        )

    def _build_assignment_result(
        self,
        *,
        items: Sequence[Dict[str, Any]],
        category_states: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        assignments: Dict[str, List[str]] = {
            str(state.get("temp_id") or "").strip(): []
            for state in category_states
            if isinstance(state, dict) and str(state.get("temp_id") or "").strip()
        }
        question_tokens = self._tokenize_grouping_text(getattr(self, "question", ""))
        low_threshold = float(getattr(self, "relation_grouping_score_low_threshold", 1.5))
        ambiguity_margin = float(getattr(self, "relation_grouping_ambiguity_margin", 0.35))
        ambiguous_items: List[Dict[str, Any]] = []
        residual_ids: List[str] = []
        top_scores: List[float] = []
        score_summary: Dict[str, Dict[str, float]] = {}
        item_score_logs: List[Dict[str, Any]] = []
        residual_reason_counts: Dict[str, int] = collections.Counter()
        bucket_score_summary: Dict[str, Dict[str, Any]] = {}
        state_by_bucket_id: Dict[str, Dict[str, Any]] = {}
        bucket_overlap_summary = self._build_bucket_overlap_summary(category_states)

        for state in category_states or []:
            if not isinstance(state, dict):
                continue
            bucket_id = str(state.get("temp_id") or "").strip()
            if not bucket_id:
                continue
            state_by_bucket_id[bucket_id] = state
            bucket_score_summary[bucket_id] = {
                "bucket_id": bucket_id,
                "label": str(state.get("label") or "").strip() or bucket_id,
                "description": str(state.get("description") or "").strip() or str(state.get("label") or "").strip() or bucket_id,
                "member_count_before": int(state.get("member_count") or 0),
                "anchors": [str(rel).strip() for rel in (state.get("anchor_relations") or []) if str(rel).strip()][:3],
                "negative_cues": [str(x).strip() for x in (state.get("negative_cues") or []) if str(x).strip()][:4],
                "top1_candidate_count": 0,
                "top2_candidate_count": 0,
                "assigned_count": 0,
                "ambiguous_top1_count": 0,
                "residual_top1_count": 0,
                "assigned_id_sample": [],
                "_assigned_score_sum": 0.0,
            }
            bucket_score_summary[bucket_id]["bucket_overlap_summary"] = copy.deepcopy(bucket_overlap_summary.get(bucket_id) or {})

        for item in items or []:
            if not isinstance(item, dict):
                continue
            rid = str(item.get("id") or "").strip()
            if not rid:
                continue
            ranked: List[Tuple[float, str, Dict[str, float]]] = []
            for state in category_states or []:
                if not isinstance(state, dict):
                    continue
                bucket_id = str(state.get("temp_id") or "").strip()
                if not bucket_id:
                    continue
                score, parts = self._score_bucket_fit(item, state, question_tokens=question_tokens)
                ranked.append((float(score), bucket_id, parts))
            ranked.sort(key=lambda rec: (rec[0], rec[1]), reverse=True)
            if not ranked:
                residual_ids.append(rid)
                residual_reason_counts["no_candidate"] += 1
                item_score_logs.append(
                    {
                        "id": rid,
                        "relation": str(item.get("relation") or "").strip(),
                        "src_type_hint": str(item.get("src_type_hint") or "").strip() or "unknown",
                        "dst_type_hint": str(item.get("dst_type_hint") or "").strip() or "unknown",
                        "decision": "residual",
                        "decision_reason": "no_candidate",
                        "top_candidates": [],
                    }
                )
                continue
            top_score, top_bucket, top_parts = ranked[0]
            top_scores.append(top_score)
            second_score = ranked[1][0] if len(ranked) > 1 else None
            score_summary[rid] = {
                "top_score": float(top_score),
                "second_score": float(second_score) if second_score is not None else -1.0,
            }
            top_bucket_summary = bucket_score_summary.get(top_bucket)
            if isinstance(top_bucket_summary, dict):
                top_bucket_summary["top1_candidate_count"] = int(top_bucket_summary.get("top1_candidate_count") or 0) + 1
            if len(ranked) > 1:
                second_bucket = str(ranked[1][1] or "").strip()
                second_bucket_summary = bucket_score_summary.get(second_bucket)
                if isinstance(second_bucket_summary, dict):
                    second_bucket_summary["top2_candidate_count"] = int(second_bucket_summary.get("top2_candidate_count") or 0) + 1
            top_candidates: List[Dict[str, Any]] = []
            for score, bucket_id, parts in ranked[:3]:
                state = state_by_bucket_id.get(bucket_id) or {}
                top_candidates.append(
                    {
                        "bucket_id": bucket_id,
                        "label": str(state.get("label") or "").strip() or bucket_id,
                        "score": float(score),
                        "score_parts": {
                            "hinted": float(parts.get("hinted") or 0.0),
                            "lexical": float(parts.get("lexical") or 0.0),
                            "unique_anchor": float(parts.get("unique_anchor") or 0.0),
                            "shared_anchor": float(parts.get("shared_anchor") or 0.0),
                            "namespace_prefix": float(parts.get("namespace_prefix") or 0.0),
                            "path_shape": float(parts.get("path_shape") or 0.0),
                            "type": float(parts.get("type") or 0.0),
                            "question": float(parts.get("question") or 0.0),
                            "negative": float(parts.get("negative") or 0.0),
                            "weak_namespace_penalty": float(parts.get("weak_namespace_penalty") or 0.0),
                        },
                        "anchors": [str(rel).strip() for rel in (state.get("anchor_relations") or []) if str(rel).strip()][:2],
                        "negative_cues": [str(x).strip() for x in (state.get("negative_cues") or []) if str(x).strip()][:2],
                        "unique_token_hits": list(parts.get("unique_token_hits") or [])[:6],
                        "shared_token_hits": list(parts.get("shared_token_hits") or [])[:6],
                        "namespace_prefix_hits": list(parts.get("namespace_prefix_hits") or [])[:3],
                        "path_shape_hits": list(parts.get("path_shape_hits") or [])[:3],
                        "bucket_overlap_max": float(parts.get("bucket_overlap_max") or 0.0),
                    }
                )
            if top_score < low_threshold:
                residual_ids.append(rid)
                residual_reason_counts["low_score"] += 1
                if isinstance(top_bucket_summary, dict):
                    top_bucket_summary["residual_top1_count"] = int(top_bucket_summary.get("residual_top1_count") or 0) + 1
                item_score_logs.append(
                    {
                        "id": rid,
                        "relation": str(item.get("relation") or "").strip(),
                        "src_type_hint": str(item.get("src_type_hint") or "").strip() or "unknown",
                        "dst_type_hint": str(item.get("dst_type_hint") or "").strip() or "unknown",
                        "decision": "residual",
                        "decision_reason": "low_score",
                        "chosen_bucket_id": top_bucket,
                        "top_score": float(top_score),
                        "second_score": float(second_score) if second_score is not None else None,
                        "thresholds": {
                            "low_score_threshold": float(low_threshold),
                            "ambiguity_margin": float(ambiguity_margin),
                        },
                        "top_candidates": top_candidates,
                    }
                )
                continue
            if second_score is not None and (top_score - second_score) < ambiguity_margin:
                candidate_scores = collections.OrderedDict(
                    (bucket_id, float(score))
                    for score, bucket_id, _parts in ranked[:3]
                )
                ambiguous_items.append(
                    {
                        "id": rid,
                        "relation": str(item.get("relation") or "").strip(),
                        "src_type_hint": str(item.get("src_type_hint") or "").strip() or "unknown",
                        "dst_type_hint": str(item.get("dst_type_hint") or "").strip() or "unknown",
                        "candidate_scores": candidate_scores,
                        "top_score": float(top_score),
                        "score_parts": top_parts,
                    }
                )
                residual_reason_counts["small_margin"] += 1
                if isinstance(top_bucket_summary, dict):
                    top_bucket_summary["ambiguous_top1_count"] = int(top_bucket_summary.get("ambiguous_top1_count") or 0) + 1
                item_score_logs.append(
                    {
                        "id": rid,
                        "relation": str(item.get("relation") or "").strip(),
                        "src_type_hint": str(item.get("src_type_hint") or "").strip() or "unknown",
                        "dst_type_hint": str(item.get("dst_type_hint") or "").strip() or "unknown",
                        "decision": "ambiguous",
                        "decision_reason": "small_margin",
                        "chosen_bucket_id": top_bucket,
                        "top_score": float(top_score),
                        "second_score": float(second_score) if second_score is not None else None,
                        "score_margin": float(top_score - second_score) if second_score is not None else None,
                        "thresholds": {
                            "low_score_threshold": float(low_threshold),
                            "ambiguity_margin": float(ambiguity_margin),
                        },
                        "top_candidates": top_candidates,
                    }
                )
                continue
            assignments[top_bucket].append(rid)
            if isinstance(top_bucket_summary, dict):
                top_bucket_summary["assigned_count"] = int(top_bucket_summary.get("assigned_count") or 0) + 1
                top_bucket_summary["_assigned_score_sum"] = float(top_bucket_summary.get("_assigned_score_sum") or 0.0) + float(top_score)
                assigned_sample = list(top_bucket_summary.get("assigned_id_sample") or [])
                if rid not in assigned_sample and len(assigned_sample) < 6:
                    assigned_sample.append(rid)
                top_bucket_summary["assigned_id_sample"] = assigned_sample
            item_score_logs.append(
                {
                    "id": rid,
                    "relation": str(item.get("relation") or "").strip(),
                    "src_type_hint": str(item.get("src_type_hint") or "").strip() or "unknown",
                    "dst_type_hint": str(item.get("dst_type_hint") or "").strip() or "unknown",
                    "decision": "assigned",
                    "decision_reason": "top1_confident",
                    "chosen_bucket_id": top_bucket,
                    "top_score": float(top_score),
                    "second_score": float(second_score) if second_score is not None else None,
                    "score_margin": float(top_score - second_score) if second_score is not None else None,
                    "thresholds": {
                        "low_score_threshold": float(low_threshold),
                        "ambiguity_margin": float(ambiguity_margin),
                    },
                    "top_candidates": top_candidates,
                }
            )

        assignment_score_summary = {
            "item_count": len([item for item in items or [] if isinstance(item, dict) and str(item.get("id") or "").strip()]),
            "assigned_count": sum(len(v) for v in assignments.values()),
            "ambiguous_count": len(ambiguous_items),
            "residual_count": len(residual_ids),
            "avg_top_score": float(sum(top_scores) / len(top_scores)) if top_scores else 0.0,
        }
        for bucket_id, summary in list(bucket_score_summary.items()):
            assigned_count = int(summary.get("assigned_count") or 0)
            assigned_score_sum = float(summary.get("_assigned_score_sum") or 0.0)
            summary["avg_assigned_score"] = float(assigned_score_sum / assigned_count) if assigned_count else 0.0
            summary.pop("_assigned_score_sum", None)
        return {
            "assignments": assignments,
            "ambiguous_items": ambiguous_items,
            "residual_ids": self._normalize_grouping_ids(residual_ids),
            "assignment_score_summary": assignment_score_summary,
            "score_summary": score_summary,
            "item_score_logs": item_score_logs,
            "bucket_score_summary": bucket_score_summary,
            "bucket_overlap_summary": bucket_overlap_summary,
            "bucket_similarity_summary": bucket_overlap_summary,
            "residual_reason_counts": dict(residual_reason_counts),
            "assignment_config": {
                "low_score_threshold": float(low_threshold),
                "ambiguity_margin": float(ambiguity_margin),
            },
        }

    def _parse_ambiguous_assignment_response(
        self,
        raw: Any,
        *,
        valid_ids: Set[str],
        valid_bucket_ids: Set[str],
    ) -> Optional[Dict[str, Any]]:
        obj = self._parse_grouping_json_value(raw)
        parse_shape = ""
        if isinstance(obj, list):
            parse_shape = "array"
            decisions_raw = obj
        elif isinstance(obj, dict):
            parse_shape = "object"
            decisions_raw = obj.get("decisions")
        else:
            decisions_raw = None
        if not isinstance(decisions_raw, list):
            return None
        raw_valid: List[Tuple[str, str]] = []
        for rec in decisions_raw:
            if not isinstance(rec, dict):
                continue
            rid = str(rec.get("id") or "").strip()
            bucket_id = str(rec.get("bucket_id") or "").strip()
            target = rec.get("target")
            if isinstance(target, dict):
                target_type = str(target.get("type") or "").strip().lower()
                if target_type == "existing":
                    bucket_id = str(target.get("bucket_id") or "").strip()
                elif target_type == "residual":
                    bucket_id = "__RESIDUAL__"
            if rid in valid_ids and (bucket_id in valid_bucket_ids or bucket_id == "__RESIDUAL__"):
                raw_valid.append((rid, bucket_id))
        decision_map: "collections.OrderedDict[str, str]" = collections.OrderedDict()
        for rid, bucket_id in raw_valid:
            if rid in decision_map:
                del decision_map[rid]
            decision_map[rid] = bucket_id
        out = [{"id": rid, "bucket_id": bucket_id} for rid, bucket_id in decision_map.items()]
        missing_after_parse = [rid for rid in self._normalize_grouping_ids(valid_ids) if rid not in decision_map]
        return {
            "decisions": out,
            "_parse_shape": parse_shape,
            "_raw_decision_count": len(raw_valid),
            "_deduped_decision_count": max(0, len(raw_valid) - len(out)),
            "_missing_decision_ids_after_parse": missing_after_parse,
        }

    def _validate_ambiguous_assignment_response(
        self,
        parsed: Dict[str, Any],
        *,
        ambiguous_ids: Sequence[str],
        valid_bucket_ids: Sequence[str],
    ) -> List[str]:
        valid = set(self._normalize_grouping_ids(valid_bucket_ids))
        errs: List[str] = []
        for rec in parsed.get("decisions") or []:
            if not isinstance(rec, dict):
                continue
            rid = str(rec.get("id") or "").strip()
            bucket_id = str(rec.get("bucket_id") or "").strip()
            if rid not in set(self._normalize_grouping_ids(ambiguous_ids)):
                errs.append(f"unknown_decision_id:{rid}")
            if bucket_id not in valid and bucket_id != "__RESIDUAL__":
                errs.append(f"invalid_bucket_id:{rid}:{bucket_id}")
        return errs

    def _apply_ambiguous_decisions(
        self,
        *,
        category_states: Sequence[Dict[str, Any]],
        parsed: Dict[str, Any],
    ) -> Tuple[Dict[str, List[str]], List[str]]:
        valid_bucket_ids = {
            str(state.get("temp_id") or "").strip()
            for state in category_states or []
            if isinstance(state, dict) and str(state.get("temp_id") or "").strip()
        }
        assignments: Dict[str, List[str]] = {bucket_id: [] for bucket_id in valid_bucket_ids}
        residual_ids: List[str] = []
        for rec in parsed.get("decisions") or []:
            if not isinstance(rec, dict):
                continue
            rid = str(rec.get("id") or "").strip()
            bucket_id = str(rec.get("bucket_id") or "").strip()
            if not rid:
                continue
            if bucket_id == "__RESIDUAL__":
                residual_ids.append(rid)
            elif bucket_id in assignments:
                assignments[bucket_id].append(rid)
            else:
                residual_ids.append(rid)
        return assignments, self._normalize_grouping_ids(residual_ids)

    def _should_trigger_residual_split(
        self,
        *,
        residual_count: int,
        total_count: int,
        current_bucket_count: int,
        max_groups: int,
        depth_level: int,
        max_depth: int,
    ) -> bool:
        if depth_level >= max_depth:
            return False
        if residual_count < int(getattr(self, "relation_grouping_residual_split_min_count", 8)):
            return False
        ratio = float(residual_count) / float(max(1, total_count))
        return ratio > float(getattr(self, "relation_grouping_residual_split_ratio", 0.2))

    def _is_grouping_unstable(
        self,
        *,
        unresolved_count: int,
        total_count: int,
    ) -> bool:
        if unresolved_count < int(getattr(self, "relation_grouping_unresolved_retry_min_count", 12)):
            return False
        ratio = float(unresolved_count) / float(max(1, total_count))
        return ratio > float(getattr(self, "relation_grouping_unresolved_retry_ratio", 0.25))

    def _parse_incremental_chunk_assign_response(
        self,
        raw: Any,
        *,
        valid_item_ids: Set[str],
        existing_category_ids: Set[str],
    ) -> Optional[Dict[str, Any]]:
        obj = self._parse_grouping_response_obj(raw)
        if not isinstance(obj, dict):
            return None
        existing_raw = obj.get("existing_assignments")
        new_raw = obj.get("new_groups")
        if not isinstance(existing_raw, list):
            existing_raw = []
        if not isinstance(new_raw, list):
            new_raw = []
        out_existing: List[Dict[str, Any]] = []
        for rec in existing_raw:
            if not isinstance(rec, dict):
                continue
            cat_id = str(rec.get("category_id") or "").strip()
            if not cat_id or cat_id not in existing_category_ids:
                continue
            members = [
                str(rid).strip()
                for rid in (rec.get("members") or [])
                if str(rid).strip() in valid_item_ids
            ]
            out_existing.append({"category_id": cat_id, "members": members})
        out_new: List[Dict[str, Any]] = []
        for idx, rec in enumerate(new_raw, 1):
            if not isinstance(rec, dict):
                continue
            members = [
                str(rid).strip()
                for rid in (rec.get("members") or [])
                if str(rid).strip() in valid_item_ids
            ]
            out_new.append(
                {
                    "label": str(rec.get("label") or "").strip() or f"New Group {idx}",
                    "description": str(rec.get("description") or "").strip() or str(rec.get("label") or "").strip() or f"New Group {idx}",
                    "members": members,
                }
            )
        return {"existing_assignments": out_existing, "new_groups": out_new}

    def _validate_incremental_chunk_assign_response(
        self,
        parsed: Dict[str, Any],
        *,
        item_ids: Sequence[str],
        existing_category_ids: Sequence[str],
    ) -> List[str]:
        ids_order = [str(rid).strip() for rid in item_ids if str(rid).strip()]
        if not ids_order:
            return ["no_relation_ids"]
        existing_ids = {str(cid).strip() for cid in existing_category_ids if str(cid).strip()}
        counts: Dict[str, int] = collections.Counter()
        errs: List[str] = []
        existing_raw = parsed.get("existing_assignments") if isinstance(parsed, dict) else []
        new_raw = parsed.get("new_groups") if isinstance(parsed, dict) else []
        new_group_cap = max(1, int(getattr(self, "relation_grouping_chunk_new_group_cap", 2)))
        if not isinstance(existing_raw, list):
            existing_raw = []
        if not isinstance(new_raw, list):
            new_raw = []
        if len(new_raw) > new_group_cap:
            errs.append(f"too_many_new_groups:{len(new_raw)}>{new_group_cap}")
        for rec in existing_raw:
            if not isinstance(rec, dict):
                errs.append("existing_assignment_not_object")
                continue
            cat_id = str(rec.get("category_id") or "").strip()
            if cat_id not in existing_ids:
                errs.append(f"unknown_existing_category_id:{cat_id}")
            members = [str(rid).strip() for rid in (rec.get("members") or []) if str(rid).strip()]
            for rid in members:
                counts[rid] += 1
        for idx, rec in enumerate(new_raw, 1):
            if not isinstance(rec, dict):
                errs.append(f"new_group_not_object:{idx}")
                continue
            label = str(rec.get("label") or "").strip()
            if not label:
                errs.append(f"new_group_missing_label:{idx}")
            members = [str(rid).strip() for rid in (rec.get("members") or []) if str(rid).strip()]
            if not members:
                errs.append(f"new_group_empty:{idx}")
            for rid in members:
                counts[rid] += 1
        missing = [rid for rid in ids_order if counts.get(rid, 0) == 0]
        duplicate = [rid for rid in ids_order if counts.get(rid, 0) > 1]
        if missing:
            errs.append("missing_ids:" + ",".join(missing[:12]))
        if duplicate:
            errs.append("duplicate_ids:" + ",".join(duplicate[:12]))
        return errs

    def _parse_duplicate_id_repair_response(
        self,
        raw: Any,
        *,
        valid_ids: Set[str],
        valid_group_ids: Set[str],
    ) -> Optional[Dict[str, Any]]:
        obj = self._parse_grouping_response_obj(raw)
        if not isinstance(obj, dict):
            return None
        out: List[Dict[str, str]] = []
        for rec in obj.get("keep_assignments") or []:
            if not isinstance(rec, dict):
                continue
            rid = str(rec.get("id") or "").strip()
            gid = str(rec.get("group_id") or "").strip()
            if rid in valid_ids and gid in valid_group_ids:
                out.append({"id": rid, "group_id": gid})
        return {"keep_assignments": out}

    def _validate_duplicate_id_repair_response(
        self,
        parsed: Dict[str, Any],
        *,
        duplicate_ids: Sequence[str],
        valid_group_ids: Sequence[str],
    ) -> List[str]:
        target_ids = [str(rid).strip() for rid in duplicate_ids if str(rid).strip()]
        group_ids = {str(gid).strip() for gid in valid_group_ids if str(gid).strip()}
        counts: Dict[str, int] = collections.Counter()
        errs: List[str] = []
        for rec in parsed.get("keep_assignments") or []:
            if not isinstance(rec, dict):
                errs.append("assignment_not_object")
                continue
            rid = str(rec.get("id") or "").strip()
            gid = str(rec.get("group_id") or "").strip()
            if rid not in target_ids:
                errs.append(f"unknown_repair_id:{rid}")
            if gid not in group_ids:
                errs.append(f"unknown_group_id:{gid}")
            counts[rid] += 1
        missing = [rid for rid in target_ids if counts.get(rid, 0) == 0]
        duplicate = [rid for rid in target_ids if counts.get(rid, 0) > 1]
        if missing:
            errs.append("missing_ids:" + ",".join(missing[:12]))
        if duplicate:
            errs.append("duplicate_ids:" + ",".join(duplicate[:12]))
        return errs

    def _parse_missing_id_repair_response(
        self,
        raw: Any,
        *,
        valid_ids: Set[str],
        valid_group_ids: Set[str],
    ) -> Optional[Dict[str, Any]]:
        obj = self._parse_grouping_response_obj(raw)
        if not isinstance(obj, dict):
            return None
        assignments: List[Dict[str, str]] = []
        for rec in obj.get("assignments") or []:
            if not isinstance(rec, dict):
                continue
            rid = str(rec.get("id") or "").strip()
            gid = str(rec.get("group_id") or "").strip()
            if rid in valid_ids and gid in valid_group_ids:
                assignments.append({"id": rid, "group_id": gid})
        new_group_obj = obj.get("new_group")
        new_group: Optional[Dict[str, Any]] = None
        if isinstance(new_group_obj, dict):
            members = [str(rid).strip() for rid in (new_group_obj.get("members") or []) if str(rid).strip() in valid_ids]
            new_group = {
                "label": str(new_group_obj.get("label") or "").strip(),
                "description": str(new_group_obj.get("description") or "").strip(),
                "members": members,
            }
        return {"assignments": assignments, "new_group": new_group}

    def _validate_missing_id_repair_response(
        self,
        parsed: Dict[str, Any],
        *,
        missing_ids: Sequence[str],
        valid_group_ids: Sequence[str],
    ) -> List[str]:
        target_ids = [str(rid).strip() for rid in missing_ids if str(rid).strip()]
        group_ids = {str(gid).strip() for gid in valid_group_ids if str(gid).strip()}
        counts: Dict[str, int] = collections.Counter()
        errs: List[str] = []
        for rec in parsed.get("assignments") or []:
            if not isinstance(rec, dict):
                errs.append("assignment_not_object")
                continue
            rid = str(rec.get("id") or "").strip()
            gid = str(rec.get("group_id") or "").strip()
            if rid not in target_ids:
                errs.append(f"unknown_repair_id:{rid}")
            if gid not in group_ids:
                errs.append(f"unknown_group_id:{gid}")
            counts[rid] += 1
        new_group = parsed.get("new_group")
        if new_group:
            if _is_generic_group_label(str(new_group.get("label") or "").strip()):
                errs.append("new_group_label_generic")
            for rid in [str(rid).strip() for rid in (new_group.get("members") or []) if str(rid).strip()]:
                if rid not in target_ids:
                    errs.append(f"unknown_new_group_id:{rid}")
                counts[rid] += 1
        missing = [rid for rid in target_ids if counts.get(rid, 0) == 0]
        duplicate = [rid for rid in target_ids if counts.get(rid, 0) > 1]
        if missing:
            errs.append("missing_ids:" + ",".join(missing[:12]))
        if duplicate:
            errs.append("duplicate_ids:" + ",".join(duplicate[:12]))
        return errs

    def _parse_incremental_consolidate_response(
        self,
        raw: Any,
        *,
        valid_category_ids: Set[str],
    ) -> Optional[List[Dict[str, Any]]]:
        obj = self._parse_grouping_response_obj(raw)
        if not isinstance(obj, dict):
            return None
        groups_raw = obj.get("groups")
        if not isinstance(groups_raw, list):
            return None
        out: List[Dict[str, Any]] = []
        for idx, rec in enumerate(groups_raw, 1):
            if not isinstance(rec, dict):
                continue
            member_category_ids = [
                str(cid).strip()
                for cid in (rec.get("member_category_ids") or [])
                if str(cid).strip() in valid_category_ids
            ]
            out.append(
                {
                    "label": str(rec.get("label") or "").strip() or f"Group {idx}",
                    "description": str(rec.get("description") or "").strip() or str(rec.get("label") or "").strip() or f"Group {idx}",
                    "member_category_ids": member_category_ids,
                }
            )
        return out

    def _validate_incremental_consolidate_response(
        self,
        groups: Sequence[Dict[str, Any]],
        *,
        category_ids: Sequence[str],
    ) -> List[str]:
        ids_order = [str(cid).strip() for cid in category_ids if str(cid).strip()]
        if not ids_order:
            return ["no_category_ids"]
        min_groups = min(max(1, int(getattr(self, "relation_grouping_top_min_groups", 3))), len(ids_order))
        max_groups = min(int(getattr(self, "relation_grouping_top_max_groups", 6)), len(ids_order))
        errs: List[str] = []
        if not isinstance(groups, (list, tuple)) or not groups:
            return ["groups_missing"]
        if len(groups) < min_groups:
            errs.append(f"too_few_groups:{len(groups)}<{min_groups}")
        if len(groups) > max_groups:
            errs.append(f"too_many_groups:{len(groups)}>{max_groups}")
        counts: Dict[str, int] = collections.Counter()
        for idx, rec in enumerate(groups, 1):
            if not isinstance(rec, dict):
                errs.append(f"group_not_object:{idx}")
                continue
            label = str(rec.get("label") or "").strip()
            if not label:
                errs.append(f"group_missing_label:{idx}")
            members = [str(cid).strip() for cid in (rec.get("member_category_ids") or []) if str(cid).strip()]
            if not members:
                errs.append(f"group_empty:{idx}")
            for cid in members:
                counts[cid] += 1
        missing = [cid for cid in ids_order if counts.get(cid, 0) == 0]
        duplicate = [cid for cid in ids_order if counts.get(cid, 0) > 1]
        if missing:
            errs.append("missing_category_ids:" + ",".join(missing[:12]))
        if duplicate:
            errs.append("duplicate_category_ids:" + ",".join(duplicate[:12]))
        return errs

    def _summarize_grouping_stage_result(self, parsed: Any) -> Dict[str, Any]:
        if isinstance(parsed, dict):
            if "keep_assignments" in parsed:
                keep_raw = parsed.get("keep_assignments") if isinstance(parsed.get("keep_assignments"), list) else []
                return {
                    "parsed_keep_assignment_count": len(keep_raw),
                    "parsed_keep_assignments": [
                        {
                            "id": str(rec.get("id") or "").strip(),
                            "group_id": str(rec.get("group_id") or "").strip(),
                        }
                        for rec in keep_raw
                        if isinstance(rec, dict)
                    ][:12],
                }
            if "assignments" in parsed or "new_group" in parsed:
                assignments = parsed.get("assignments") if isinstance(parsed.get("assignments"), list) else []
                new_group = parsed.get("new_group") if isinstance(parsed.get("new_group"), dict) else None
                return {
                    "parsed_assignment_count": len(assignments),
                    "parsed_assignments": [
                        {
                            "id": str(rec.get("id") or "").strip(),
                            "group_id": str(rec.get("group_id") or "").strip(),
                        }
                        for rec in assignments
                        if isinstance(rec, dict)
                    ][:12],
                    "parsed_new_group_label": str(new_group.get("label") or "").strip() if new_group else "",
                    "parsed_new_group_size": len(list(new_group.get("members") or [])) if new_group else 0,
                }
            if "decisions" in parsed:
                decisions = parsed.get("decisions") if isinstance(parsed.get("decisions"), list) else []
                return {
                    "parsed_decision_count": len(decisions),
                    "parsed_decision_sample": [
                        {
                            "id": str(rec.get("id") or "").strip(),
                            "bucket_id": str(rec.get("bucket_id") or "").strip(),
                        }
                        for rec in decisions
                        if isinstance(rec, dict)
                    ][:12],
                    "deduped_decision_count": int(parsed.get("_deduped_decision_count") or 0),
                    "missing_decision_ids_after_parse": list(parsed.get("_missing_decision_ids_after_parse") or []),
                    "ambiguous_batch_size": int(parsed.get("_ambiguous_batch_size") or 0),
                }
            if "existing_assignments" in parsed or "new_groups" in parsed:
                existing_raw = parsed.get("existing_assignments") if isinstance(parsed.get("existing_assignments"), list) else []
                new_raw = parsed.get("new_groups") if isinstance(parsed.get("new_groups"), list) else []
                return {
                    "parsed_existing_assignment_count": len(existing_raw),
                    "parsed_existing_assignment_sizes": {
                        str(rec.get("category_id") or "").strip(): len(list(rec.get("members") or []))
                        for rec in existing_raw
                        if isinstance(rec, dict)
                    },
                    "parsed_new_group_count": len(new_raw),
                    "parsed_new_group_labels": [
                        str(rec.get("label") or "").strip()
                        for rec in new_raw
                        if isinstance(rec, dict)
                    ][:12],
                    "parsed_new_group_sizes": {
                        str(rec.get("label") or "").strip() or f"new_{idx}": len(list(rec.get("members") or []))
                        for idx, rec in enumerate(new_raw, 1)
                        if isinstance(rec, dict)
                    },
                }
        if isinstance(parsed, list):
            compression_meta = next(
                (
                    {
                        "bucket_compression_applied": bool(rec.get("_bucket_compression_applied")),
                        "compressed_bucket_pairs": copy.deepcopy(rec.get("_compressed_bucket_pairs") or []),
                        "compressed_into_residual_count": int(rec.get("_compressed_into_residual_count") or 0),
                    }
                    for rec in parsed
                    if isinstance(rec, dict)
                    and (
                        bool(rec.get("_bucket_compression_applied"))
                        or list(rec.get("_compressed_bucket_pairs") or [])
                        or int(rec.get("_compressed_into_residual_count") or 0) > 0
                    )
                ),
                {},
            )
            diversification_meta = next(
                (
                    {
                        "anchor_diversification_applied": bool(rec.get("_anchor_diversification_applied")),
                        "anchor_replaced": copy.deepcopy(rec.get("_anchor_replaced") or []),
                        "anchor_dropped": copy.deepcopy(rec.get("_anchor_dropped") or []),
                        "sibling_anchor_overlap_summary": copy.deepcopy(rec.get("_sibling_anchor_overlap_summary") or []),
                    }
                    for rec in parsed
                    if isinstance(rec, dict)
                    and (
                        bool(rec.get("_anchor_diversification_applied"))
                        or list(rec.get("_anchor_replaced") or [])
                        or list(rec.get("_anchor_dropped") or [])
                    )
                ),
                {},
            )
            return {
                "parsed_group_count": len(parsed),
                "parsed_labels": [
                    str(rec.get("label") or "").strip()
                    for rec in parsed
                    if isinstance(rec, dict)
                ][:12],
                "parsed_bucket_sizes": {
                    str(rec.get("label") or "").strip() or f"group_{idx}":
                    len(list(rec.get("ids") or rec.get("member_category_ids") or []))
                    for idx, rec in enumerate(parsed, 1)
                    if isinstance(rec, dict)
                },
                "bucket_parse_shape": next((str(rec.get("_parse_shape") or "").strip() for rec in parsed if isinstance(rec, dict) and str(rec.get("_parse_shape") or "").strip()), ""),
                "anchor_clip_count": sum(int(rec.get("_anchor_clip_count") or 0) for rec in parsed if isinstance(rec, dict)),
                "sanitized_bucket_labels": [
                    {
                        "from": str(rec.get("_sanitized_label_from") or "").strip(),
                        "to": str(rec.get("label") or "").strip(),
                    }
                    for rec in parsed
                    if isinstance(rec, dict) and str(rec.get("_sanitized_label_from") or "").strip()
                ][:12],
                **compression_meta,
                **diversification_meta,
            }
        return {}

    def _parse_grouping_error_details(self, errors: Sequence[str]) -> Dict[str, Any]:
        details: Dict[str, Any] = {
            "missing_ids": [],
            "duplicate_ids": [],
            "misc_bucket_labels": [],
        }
        for err in errors or []:
            err_s = str(err or "").strip()
            if not err_s:
                continue
            if err_s.startswith("missing_ids:"):
                details["missing_ids"] = self._normalize_grouping_ids(err_s.split(":", 1)[1].split(","))
            elif err_s.startswith("duplicate_ids:"):
                details["duplicate_ids"] = self._normalize_grouping_ids(err_s.split(":", 1)[1].split(","))
            elif err_s.startswith("misc_bucket_too_large:"):
                parts = err_s.split(":", 2)
                if len(parts) >= 2:
                    label = str(parts[1] or "").strip()
                    if label:
                        details["misc_bucket_labels"].append(label)
        return details

    def _annotate_grouping_run_log(
        self,
        *,
        diagnostics: Optional[Dict[str, Any]],
        log_key: str,
        updates: Optional[Dict[str, Any]],
    ) -> None:
        if not isinstance(diagnostics, dict) or not isinstance(updates, dict):
            return
        rec = (diagnostics.get("run_logs") or {}).get(str(log_key or ""))
        if not isinstance(rec, dict):
            return
        rec.update(copy.deepcopy(updates))

    def _clean_group_specs(self, groups: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        unresolved_ids: List[str] = []
        seen_unresolved: Set[str] = set()
        for group in groups or []:
            if not isinstance(group, dict):
                continue
            ids = [str(rid).strip() for rid in (group.get("ids") or []) if str(rid).strip()]
            if not ids:
                continue
            label = str(group.get("label") or "").strip() or "Group"
            if label.lower() == "unresolved":
                for rid in ids:
                    if rid not in seen_unresolved:
                        seen_unresolved.add(rid)
                        unresolved_ids.append(rid)
                continue
            out.append(
                {
                    "label": label,
                    "description": str(group.get("description") or "").strip() or label,
                    "ids": ids,
                }
            )
        if unresolved_ids:
            out.append(
                {
                    "label": "Unresolved",
                    "description": "relations that could not be grouped reliably",
                    "ids": unresolved_ids,
                }
            )
        return out

    def _merge_ids_into_unresolved_group(
        self,
        groups: Sequence[Dict[str, Any]],
        *,
        unresolved_ids: Sequence[str],
    ) -> List[Dict[str, Any]]:
        target = self._normalize_grouping_ids(unresolved_ids)
        if not target:
            return self._clean_group_specs(groups)
        target_set = set(target)
        out: List[Dict[str, Any]] = []
        merged_unresolved: List[str] = []
        seen_unresolved: Set[str] = set()
        for group in groups or []:
            if not isinstance(group, dict):
                continue
            label = str(group.get("label") or "").strip() or "Group"
            description = str(group.get("description") or "").strip() or label
            ids = [str(rid).strip() for rid in (group.get("ids") or []) if str(rid).strip()]
            kept = [rid for rid in ids if rid not in target_set]
            moved = [rid for rid in ids if rid in target_set]
            if label.lower() == "unresolved":
                moved = ids
                kept = []
            for rid in moved:
                if rid not in seen_unresolved:
                    seen_unresolved.add(rid)
                    merged_unresolved.append(rid)
            if kept:
                out.append({"label": label, "description": description, "ids": kept})
        for rid in target:
            if rid not in seen_unresolved:
                seen_unresolved.add(rid)
                merged_unresolved.append(rid)
        if merged_unresolved:
            out.append(
                {
                    "label": "Unresolved",
                    "description": "relations that could not be grouped reliably",
                    "ids": merged_unresolved,
                }
            )
        return self._clean_group_specs(out)

    def _record_grouping_run_log(
        self,
        *,
        diagnostics: Optional[Dict[str, Any]],
        log_key: str,
        run_diag: Dict[str, Any],
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not isinstance(diagnostics, dict):
            return
        run_logs = diagnostics.setdefault("run_logs", {})
        rec = copy.deepcopy(run_diag) if isinstance(run_diag, dict) else {}
        rec["path"] = str(log_key or "")
        if isinstance(extra, dict):
            rec.update(copy.deepcopy(extra))
        run_logs[str(log_key or "")] = rec
        final_errors = [str(err).strip() for err in (rec.get("final_errors") or []) if str(err).strip()]
        if final_errors:
            failed_run_paths = diagnostics.setdefault("failed_run_paths", [])
            if str(log_key or "") not in failed_run_paths:
                failed_run_paths.append(str(log_key or ""))

    def _mark_grouping_run_log_fallback(
        self,
        *,
        diagnostics: Optional[Dict[str, Any]],
        log_key: str,
        fallback_level: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not isinstance(diagnostics, dict):
            return
        rec = (diagnostics.get("run_logs") or {}).get(str(log_key or ""))
        if not isinstance(rec, dict):
            return
        rec["fell_to_unresolved"] = True
        rec["fallback_level"] = str(fallback_level or "").strip()
        if isinstance(extra, dict):
            rec.update(copy.deepcopy(extra))

    def _run_incremental_grouping_stage_with_repair(
        self,
        *,
        mode: str,
        log_key: str,
        node_id: str,
        item_ids: Sequence[str],
        prompt_text: str,
        parser,
        validator,
        diagnostics: Optional[Dict[str, Any]],
        extra_log: Optional[Dict[str, Any]] = None,
        stop_on_validate_failure: bool = False,
    ) -> Tuple[Optional[Any], Dict[str, Any]]:
        attempts: List[Dict[str, Any]] = []
        raw_prev: Any = None
        last_parsed: Optional[Any] = None
        prompt_base = str(prompt_text or "").strip()
        for attempt_idx in range(max(0, int(getattr(self, "relation_grouping_repair_max_retry", 2))) + 1):
            if attempt_idx == 0:
                cur_prompt = prompt_base
            else:
                prev_errors = attempts[-1].get("errors") or ["invalid_output"]
                cur_prompt = "\n".join(
                    [
                        prompt_base,
                        "",
                        "Previous output was invalid. Fix only the invalid parts.",
                        "Validation errors:",
                        "\n".join(f"- {err}" for err in prev_errors),
                        "",
                        "Previous output:",
                        str(raw_prev or "").strip() or "<empty>",
                    ]
                ).strip()
            attempt_rec: Dict[str, Any] = {
                "attempt": attempt_idx + 1,
                "mode": str(mode or "").strip(),
                "node_id": str(node_id or "").strip(),
                "item_count": len([str(rid).strip() for rid in item_ids if str(rid).strip()]),
                "item_id_sample": [str(rid).strip() for rid in item_ids if str(rid).strip()][:12],
                "prompt_chars": len(cur_prompt),
                "prompt_preview": self._truncate_grouping_debug_text(cur_prompt, limit=1200),
                "status": "",
                "errors": [],
            }
            prompt_tokens = self._prompt_token_count(cur_prompt)
            if prompt_tokens is not None:
                attempt_rec["prompt_tokens"] = prompt_tokens
            if self._include_full_grouping_debug_text():
                attempt_rec["prompt_full"] = str(cur_prompt or "")
            if isinstance(extra_log, dict):
                attempt_rec.update(copy.deepcopy(extra_log))
            try:
                llm_t0 = time.perf_counter()
                raw = self.llm.invoke(cur_prompt, temperature=0.0, expect_json=True)
                llm_duration_ms = (time.perf_counter() - llm_t0) * 1000.0
                self._profile_emit(
                    "grouping.llm_invoke",
                    level="trace",
                    callsite="group_assignment_loop",
                    node_id=str(node_id or "").strip(),
                    prompt_chars=len(cur_prompt),
                    prompt_tokens=prompt_tokens,
                    duration_ms=llm_duration_ms,
                )
            except Exception as exc:
                err = f"invoke_failed:{exc}"
                llm_duration_ms = (time.perf_counter() - llm_t0) * 1000.0
                self._profile_emit(
                    "grouping.llm_invoke",
                    level="trace",
                    callsite="group_assignment_loop",
                    node_id=str(node_id or "").strip(),
                    prompt_chars=len(cur_prompt),
                    prompt_tokens=prompt_tokens,
                    duration_ms=llm_duration_ms,
                    ok=False,
                    exception_type=exc.__class__.__name__,
                    exception_message=str(exc),
                )
                attempt_rec["status"] = "invoke_failed"
                attempt_rec["errors"] = [err]
                attempts.append(attempt_rec)
                self._emit_grouping_llm_call(
                    callsite="group_assignment_loop",
                    prompt_text=cur_prompt,
                    prompt_tokens=prompt_tokens,
                    raw_output="",
                    duration_ms=llm_duration_ms,
                    ok=False,
                    attempt=attempt_idx + 1,
                    mode=str(mode or "").strip(),
                    log_key=str(log_key or "").strip(),
                    node_id=str(node_id or "").strip(),
                    item_ids=item_ids,
                    parent_label=str((extra_log or {}).get("parent_label") or "").strip(),
                    stage_kind=str((extra_log or {}).get("stage_kind") or "").strip(),
                    errors=[err],
                    parse_ok=False,
                    validate_ok=False,
                    exception_type=exc.__class__.__name__,
                    exception_message=str(exc),
                )
                raw_prev = err
                continue
            raw_prev = raw
            attempt_rec["raw_output_chars"] = len(str(raw or ""))
            attempt_rec["raw_output_preview"] = self._truncate_grouping_debug_text(raw)
            if self._include_full_grouping_debug_text():
                attempt_rec["raw_output_full"] = str(raw or "")
            parsed = parser(raw)
            if parsed is None:
                attempt_rec["status"] = "parse_failed"
                attempt_rec["errors"] = ["parse_failed"]
                attempts.append(attempt_rec)
                self._emit_grouping_llm_call(
                    callsite="group_assignment_loop",
                    prompt_text=cur_prompt,
                    prompt_tokens=prompt_tokens,
                    raw_output=raw,
                    duration_ms=llm_duration_ms,
                    ok=True,
                    attempt=attempt_idx + 1,
                    mode=str(mode or "").strip(),
                    log_key=str(log_key or "").strip(),
                    node_id=str(node_id or "").strip(),
                    item_ids=item_ids,
                    parent_label=str((extra_log or {}).get("parent_label") or "").strip(),
                    stage_kind=str((extra_log or {}).get("stage_kind") or "").strip(),
                    errors=["parse_failed"],
                    parse_ok=False,
                    validate_ok=False,
                )
                continue
            last_parsed = copy.deepcopy(parsed)
            attempt_rec.update(self._summarize_grouping_stage_result(parsed))
            errors = list(validator(parsed) or [])
            attempt_rec["status"] = "ok" if not errors else "validate_failed"
            attempt_rec["errors"] = errors
            attempts.append(attempt_rec)
            self._emit_grouping_llm_call(
                callsite="group_assignment_loop",
                prompt_text=cur_prompt,
                prompt_tokens=prompt_tokens,
                raw_output=raw,
                duration_ms=llm_duration_ms,
                ok=True,
                attempt=attempt_idx + 1,
                mode=str(mode or "").strip(),
                log_key=str(log_key or "").strip(),
                node_id=str(node_id or "").strip(),
                item_ids=item_ids,
                parent_label=str((extra_log or {}).get("parent_label") or "").strip(),
                stage_kind=str((extra_log or {}).get("stage_kind") or "").strip(),
                errors=errors,
                parse_ok=True,
                validate_ok=not bool(errors),
            )
            if not errors:
                run_diag = {
                    "attempts": attempts,
                    "repaired": attempt_idx > 0,
                    "repair_count": attempt_idx,
                    "final_errors": [],
                    "last_parsed": copy.deepcopy(parsed),
                }
                self._record_grouping_run_log(
                    diagnostics=diagnostics,
                    log_key=log_key,
                    run_diag=run_diag,
                    extra={"mode": mode, **(extra_log or {})},
                )
                return parsed, run_diag
            if stop_on_validate_failure:
                run_diag = {
                    "attempts": attempts,
                    "repaired": attempt_idx > 0,
                    "repair_count": attempt_idx,
                    "final_errors": list(errors),
                    "last_parsed": copy.deepcopy(parsed),
                }
                self._record_grouping_run_log(
                    diagnostics=diagnostics,
                    log_key=log_key,
                    run_diag=run_diag,
                    extra={"mode": mode, **(extra_log or {})},
                )
                return None, run_diag
        run_diag = {
            "attempts": attempts,
            "repaired": any(bool(a.get("attempt", 0) > 1) for a in attempts),
            "repair_count": max(0, len(attempts) - 1),
            "final_errors": list((attempts[-1].get("errors") if attempts else []) or ["classification_failed"]),
            "last_parsed": copy.deepcopy(last_parsed),
        }
        self._record_grouping_run_log(
            diagnostics=diagnostics,
            log_key=log_key,
            run_diag=run_diag,
            extra={"mode": mode, **(extra_log or {})},
        )
        return None, run_diag

    def _apply_duplicate_id_repair(
        self,
        groups: Sequence[Dict[str, Any]],
        *,
        group_views: Sequence[Dict[str, Any]],
        parsed: Dict[str, Any],
    ) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
        groups_copy = [copy.deepcopy(group) for group in groups if isinstance(group, dict)]
        view_by_id = {
            str(view.get("group_id") or "").strip(): int(view.get("index"))
            for view in group_views
            if isinstance(view, dict) and str(view.get("group_id") or "").strip()
        }
        unresolved_ids: List[str] = []
        touched_labels: List[str] = []
        keep_map = {
            str(rec.get("id") or "").strip(): str(rec.get("group_id") or "").strip()
            for rec in (parsed.get("keep_assignments") or [])
            if isinstance(rec, dict)
        }
        target_ids = [rid for rid in keep_map.keys() if rid]
        for rid in target_ids:
            target_idx = view_by_id.get(keep_map.get(rid, ""))
            if target_idx is None or target_idx >= len(groups_copy):
                unresolved_ids.append(rid)
                continue
            for idx, group in enumerate(groups_copy):
                ids = [str(x).strip() for x in (group.get("ids") or []) if str(x).strip()]
                if rid in ids and idx != target_idx:
                    group["ids"] = [x for x in ids if x != rid]
            target_group = groups_copy[target_idx]
            target_ids_now = [str(x).strip() for x in (target_group.get("ids") or []) if str(x).strip()]
            if rid not in target_ids_now:
                target_ids_now.append(rid)
            target_group["ids"] = target_ids_now
            label = str(target_group.get("label") or "").strip()
            if label and label not in touched_labels:
                touched_labels.append(label)
        return self._clean_group_specs(groups_copy), self._normalize_grouping_ids(unresolved_ids), touched_labels

    def _apply_missing_id_repair(
        self,
        groups: Sequence[Dict[str, Any]],
        *,
        group_views: Sequence[Dict[str, Any]],
        parsed: Dict[str, Any],
        id_to_rel: Dict[str, str],
    ) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
        groups_copy = [copy.deepcopy(group) for group in groups if isinstance(group, dict)]
        view_by_id = {
            str(view.get("group_id") or "").strip(): int(view.get("index"))
            for view in group_views
            if isinstance(view, dict) and str(view.get("group_id") or "").strip()
        }
        unresolved_ids: List[str] = []
        touched_labels: List[str] = []
        for rec in parsed.get("assignments") or []:
            if not isinstance(rec, dict):
                continue
            rid = str(rec.get("id") or "").strip()
            target_idx = view_by_id.get(str(rec.get("group_id") or "").strip())
            if not rid or target_idx is None or target_idx >= len(groups_copy):
                if rid:
                    unresolved_ids.append(rid)
                continue
            target_group = groups_copy[target_idx]
            target_ids_now = [str(x).strip() for x in (target_group.get("ids") or []) if str(x).strip()]
            if rid not in target_ids_now:
                target_ids_now.append(rid)
            target_group["ids"] = target_ids_now
            label = str(target_group.get("label") or "").strip()
            if label and label not in touched_labels:
                touched_labels.append(label)
        new_group = parsed.get("new_group")
        if isinstance(new_group, dict):
            members = [str(rid).strip() for rid in (new_group.get("members") or []) if str(rid).strip() in id_to_rel]
            if members:
                label = str(new_group.get("label") or "").strip() or "Residual Group"
                description = str(new_group.get("description") or "").strip() or label
                groups_copy.append({"label": label, "description": description, "ids": members})
                if label not in touched_labels:
                    touched_labels.append(label)
        return self._clean_group_specs(groups_copy), self._normalize_grouping_ids(unresolved_ids), touched_labels

    def _replace_group_with_split(
        self,
        groups: Sequence[Dict[str, Any]],
        *,
        target_label: str,
        replacement_groups: Sequence[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        out: List[Dict[str, Any]] = []
        touched_labels: List[str] = []
        replaced = False
        for group in groups or []:
            if not isinstance(group, dict):
                continue
            label = str(group.get("label") or "").strip()
            if not replaced and label == target_label:
                replaced = True
                for new_group in replacement_groups or []:
                    if not isinstance(new_group, dict):
                        continue
                    out.append(copy.deepcopy(new_group))
                    new_label = str(new_group.get("label") or "").strip()
                    if new_label and new_label not in touched_labels:
                        touched_labels.append(new_label)
                continue
            out.append(copy.deepcopy(group))
        return self._clean_group_specs(out), touched_labels

    def _repair_top_init_partition(
        self,
        *,
        node_id: str,
        groups: Sequence[Dict[str, Any]],
        id_to_rel: Dict[str, str],
        item_by_id: Dict[str, Dict[str, Any]],
        errors: Sequence[str],
        diagnostics: Optional[Dict[str, Any]],
        log_key_prefix: str,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        working = self._clean_group_specs(groups)
        repair_count = 0
        fell_to_unresolved_ids: List[str] = []
        applied_repairs: List[str] = []

        def _current_errors() -> List[str]:
            return list(self._validate_relation_group_specs(working, item_ids=list(id_to_rel.keys()), mode="top_init"))

        current_errors = list(errors or _current_errors())

        error_details = self._parse_grouping_error_details(current_errors)
        duplicate_ids = error_details.get("duplicate_ids") or []
        if duplicate_ids:
            group_views = self._build_group_prompt_views(working, id_to_rel=id_to_rel)
            log_key = f"{log_key_prefix}__duplicate_ids"
            parsed, _ = self._run_incremental_grouping_stage_with_repair(
                mode="repair_duplicate_ids",
                log_key=log_key,
                node_id=str(node_id),
                item_ids=duplicate_ids,
                prompt_text=self._build_duplicate_id_repair_prompt(
                    node_id=str(node_id),
                    group_views=group_views,
                    duplicate_ids=duplicate_ids,
                    id_to_rel=id_to_rel,
                    pre_errors=current_errors,
                ),
                parser=lambda raw, valid_ids=set(duplicate_ids), valid_groups={view["group_id"] for view in group_views}: self._parse_duplicate_id_repair_response(
                    raw,
                    valid_ids=valid_ids,
                    valid_group_ids=valid_groups,
                ),
                validator=lambda parsed_obj, target_ids=duplicate_ids, valid_groups=[view["group_id"] for view in group_views]: self._validate_duplicate_id_repair_response(
                    parsed_obj,
                    duplicate_ids=target_ids,
                    valid_group_ids=valid_groups,
                ),
                diagnostics=diagnostics,
                extra_log={
                    "repair_kind": "duplicate_ids",
                    "repair_target_ids": list(duplicate_ids),
                    "pre_repair_errors": list(current_errors),
                },
            )
            if isinstance(parsed, dict):
                working, unresolved_ids, repaired_labels = self._apply_duplicate_id_repair(
                    working,
                    group_views=group_views,
                    parsed=parsed,
                )
                if unresolved_ids:
                    working = self._merge_ids_into_unresolved_group(working, unresolved_ids=unresolved_ids)
                    fell_to_unresolved_ids.extend(unresolved_ids)
                current_errors = _current_errors()
                self._annotate_grouping_run_log(
                    diagnostics=diagnostics,
                    log_key=log_key,
                    updates={
                        "post_repair_errors": list(current_errors),
                        "repaired_group_labels": list(repaired_labels),
                        "fell_to_unresolved_ids": list(unresolved_ids),
                    },
                )
                repair_count += 1
                applied_repairs.append("duplicate_ids")
            else:
                working = self._merge_ids_into_unresolved_group(working, unresolved_ids=duplicate_ids)
                fell_to_unresolved_ids.extend(duplicate_ids)
                current_errors = _current_errors()
                self._annotate_grouping_run_log(
                    diagnostics=diagnostics,
                    log_key=log_key,
                    updates={
                        "post_repair_errors": list(current_errors),
                        "repaired_group_labels": [],
                        "fell_to_unresolved_ids": list(duplicate_ids),
                    },
                )

        error_details = self._parse_grouping_error_details(current_errors)
        missing_ids = error_details.get("missing_ids") or []
        if missing_ids:
            group_views = self._build_group_prompt_views(working, id_to_rel=id_to_rel)
            log_key = f"{log_key_prefix}__missing_ids"
            parsed, _ = self._run_incremental_grouping_stage_with_repair(
                mode="repair_missing_ids",
                log_key=log_key,
                node_id=str(node_id),
                item_ids=missing_ids,
                prompt_text=self._build_missing_id_repair_prompt(
                    node_id=str(node_id),
                    group_views=group_views,
                    missing_ids=missing_ids,
                    id_to_rel=id_to_rel,
                    item_by_id=item_by_id,
                    pre_errors=current_errors,
                ),
                parser=lambda raw, valid_ids=set(missing_ids), valid_groups={view["group_id"] for view in group_views}: self._parse_missing_id_repair_response(
                    raw,
                    valid_ids=valid_ids,
                    valid_group_ids=valid_groups,
                ),
                validator=lambda parsed_obj, target_ids=missing_ids, valid_groups=[view["group_id"] for view in group_views]: self._validate_missing_id_repair_response(
                    parsed_obj,
                    missing_ids=target_ids,
                    valid_group_ids=valid_groups,
                ),
                diagnostics=diagnostics,
                extra_log={
                    "repair_kind": "missing_ids",
                    "repair_target_ids": list(missing_ids),
                    "pre_repair_errors": list(current_errors),
                },
            )
            if isinstance(parsed, dict):
                working, unresolved_ids, repaired_labels = self._apply_missing_id_repair(
                    working,
                    group_views=group_views,
                    parsed=parsed,
                    id_to_rel=id_to_rel,
                )
                if unresolved_ids:
                    working = self._merge_ids_into_unresolved_group(working, unresolved_ids=unresolved_ids)
                    fell_to_unresolved_ids.extend(unresolved_ids)
                current_errors = _current_errors()
                self._annotate_grouping_run_log(
                    diagnostics=diagnostics,
                    log_key=log_key,
                    updates={
                        "post_repair_errors": list(current_errors),
                        "repaired_group_labels": list(repaired_labels),
                        "fell_to_unresolved_ids": list(unresolved_ids),
                    },
                )
                repair_count += 1
                applied_repairs.append("missing_ids")
            else:
                working = self._merge_ids_into_unresolved_group(working, unresolved_ids=missing_ids)
                fell_to_unresolved_ids.extend(missing_ids)
                current_errors = _current_errors()
                self._annotate_grouping_run_log(
                    diagnostics=diagnostics,
                    log_key=log_key,
                    updates={
                        "post_repair_errors": list(current_errors),
                        "repaired_group_labels": [],
                        "fell_to_unresolved_ids": list(missing_ids),
                    },
                )

        error_details = self._parse_grouping_error_details(current_errors)
        for idx, group_label in enumerate(error_details.get("misc_bucket_labels") or [], 1):
            target_group = None
            for group in working:
                if str(group.get("label") or "").strip() == group_label:
                    target_group = group
                    break
            if not isinstance(target_group, dict):
                continue
            target_ids = [str(rid).strip() for rid in (target_group.get("ids") or []) if str(rid).strip() in id_to_rel]
            if not target_ids:
                continue
            group_id_to_rel = {rid: id_to_rel[rid] for rid in target_ids if rid in id_to_rel}
            log_key = f"{log_key_prefix}__misc_split_{idx:02d}"
            parsed, _ = self._run_incremental_grouping_stage_with_repair(
                mode="repair_misc_bucket_split",
                log_key=log_key,
                node_id=str(node_id),
                item_ids=target_ids,
                prompt_text=self._build_misc_bucket_split_prompt(
                    node_id=str(node_id),
                    group_label=group_label,
                    group_ids=target_ids,
                    id_to_rel=id_to_rel,
                    item_by_id=item_by_id,
                    pre_errors=current_errors,
                ),
                parser=lambda raw, local_map=group_id_to_rel: self._parse_relation_group_specs(raw, id_to_rel=local_map),
                validator=lambda split_groups, target_ids_local=target_ids: self._validate_relation_group_specs(
                    split_groups,
                    item_ids=target_ids_local,
                    mode="misc_split",
                ),
                diagnostics=diagnostics,
                extra_log={
                    "repair_kind": "misc_bucket_split",
                    "repair_target_ids": list(target_ids),
                    "pre_repair_errors": list(current_errors),
                },
            )
            if isinstance(parsed, list) and parsed:
                working, repaired_labels = self._replace_group_with_split(
                    working,
                    target_label=group_label,
                    replacement_groups=parsed,
                )
                current_errors = _current_errors()
                self._annotate_grouping_run_log(
                    diagnostics=diagnostics,
                    log_key=log_key,
                    updates={
                        "post_repair_errors": list(current_errors),
                        "repaired_group_labels": list(repaired_labels),
                        "fell_to_unresolved_ids": [],
                    },
                )
                repair_count += 1
                applied_repairs.append("misc_bucket_split")
            else:
                working = self._merge_ids_into_unresolved_group(working, unresolved_ids=target_ids)
                fell_to_unresolved_ids.extend(target_ids)
                current_errors = _current_errors()
                self._annotate_grouping_run_log(
                    diagnostics=diagnostics,
                    log_key=log_key,
                    updates={
                        "post_repair_errors": list(current_errors),
                        "repaired_group_labels": [],
                        "fell_to_unresolved_ids": list(target_ids),
                    },
                )

        current_errors = _current_errors()
        final_details = self._parse_grouping_error_details(current_errors)
        remaining_ids = self._normalize_grouping_ids(
            list(final_details.get("missing_ids") or []) + list(final_details.get("duplicate_ids") or [])
        )
        if remaining_ids:
            working = self._merge_ids_into_unresolved_group(working, unresolved_ids=remaining_ids)
            fell_to_unresolved_ids.extend(remaining_ids)
            current_errors = _current_errors()

        return self._clean_group_specs(working), {
            "repair_count": int(repair_count),
            "applied_repairs": list(applied_repairs),
            "final_errors": list(current_errors),
            "fell_to_unresolved_ids": self._normalize_grouping_ids(fell_to_unresolved_ids),
        }

    def _build_unresolved_group_spec(
        self,
        *,
        ids: Sequence[str],
        description: str,
    ) -> Optional[Dict[str, Any]]:
        cleaned = [str(rid).strip() for rid in ids if str(rid).strip()]
        if not cleaned:
            return None
        return {
            "label": "Unresolved",
            "description": str(description or "").strip() or "relations that could not be grouped reliably",
            "ids": cleaned,
            "children": [],
            "_no_split": True,
            "_source": "unresolved",
        }

    def _parse_relation_group_specs(self, raw: Any, *, id_to_rel: Dict[str, str]) -> Optional[List[Dict[str, Any]]]:
        obj = self._parse_grouping_response_obj(raw)
        if not isinstance(obj, dict):
            return None
        groups_raw = obj.get("groups")
        if not isinstance(groups_raw, list):
            return None
        valid_ids = set(id_to_rel.keys())
        groups: List[Dict[str, Any]] = []
        for idx, g in enumerate(groups_raw, 1):
            if not isinstance(g, dict):
                continue
            label = str(g.get("label") or "").strip() or f"Group {idx}"
            description = str(g.get("description") or "").strip() or label
            raw_members = g.get("members")
            members: List[str] = []
            if isinstance(raw_members, (list, tuple)):
                members = [str(rid).strip() for rid in raw_members if str(rid).strip() in valid_ids]
            elif isinstance(g.get("children"), list):
                seen: Set[str] = set()
                for child in g.get("children") or []:
                    if not isinstance(child, dict):
                        continue
                    raw_child = child.get("members")
                    if not isinstance(raw_child, (list, tuple)):
                        continue
                    for rid in raw_child:
                        rid_s = str(rid).strip()
                        if rid_s and rid_s in valid_ids and rid_s not in seen:
                            seen.add(rid_s)
                            members.append(rid_s)
            groups.append({"label": label, "description": description, "ids": members})
        return groups

    def _validate_relation_group_specs(
        self,
        groups: Sequence[Dict[str, Any]],
        *,
        item_ids: Sequence[str],
        mode: str,
    ) -> List[str]:
        errs: List[str] = []
        ids_order = [str(rid).strip() for rid in item_ids if str(rid).strip()]
        if not ids_order:
            return ["no_relation_ids"]
        if mode == "top":
            min_groups = int(getattr(self, "relation_grouping_top_min_groups", 3))
            max_groups = int(getattr(self, "relation_grouping_top_max_groups", 6))
            effective_min = min(max(1, min_groups), len(ids_order))
            effective_max = min(max_groups, len(ids_order))
        elif mode == "child":
            min_groups = int(getattr(self, "relation_grouping_child_min_groups", 2))
            max_groups = int(getattr(self, "relation_grouping_child_max_groups", 5))
            effective_min = min(max(1, min_groups), len(ids_order))
            effective_max = min(max_groups, len(ids_order))
        elif mode == "top_init":
            effective_min = 0
            effective_max = len(ids_order)
        else:
            effective_min = min(2, len(ids_order))
            effective_max = min(4, len(ids_order))
        if not isinstance(groups, (list, tuple)) or not groups:
            return ["groups_missing"]
        if effective_min and len(groups) < effective_min:
            errs.append(f"too_few_groups:{len(groups)}<{effective_min}")
        if effective_max and len(groups) > effective_max:
            errs.append(f"too_many_groups:{len(groups)}>{effective_max}")

        counts: Dict[str, int] = collections.Counter()
        seen_any = False
        misc_max = int(getattr(self, "relation_grouping_misc_max_size", 8))
        child_bucket_max = int(getattr(self, "relation_grouping_max_child_bucket_size", 12))

        for idx, g in enumerate(groups, 1):
            if not isinstance(g, dict):
                errs.append(f"group_not_object:{idx}")
                continue
            label = str(g.get("label") or "").strip()
            ids = [str(rid).strip() for rid in (g.get("ids") or []) if str(rid).strip()]
            if not label:
                errs.append(f"group_missing_label:{idx}")
            if not ids:
                errs.append(f"group_empty:{idx}")
                continue
            seen_any = True
            for rid in ids:
                if rid not in ids_order:
                    errs.append(f"unknown_relation_id:{rid}")
                counts[rid] += 1
            label_norm = label.lower()
            if ("misc" in label_norm or label_norm == "other") and len(ids) > misc_max:
                errs.append(f"misc_bucket_too_large:{label}:{len(ids)}>{misc_max}")
            if mode == "child" and len(ids) > child_bucket_max:
                errs.append(f"child_bucket_too_large:{label}:{len(ids)}>{child_bucket_max}")
            if mode == "misc_split" and _is_generic_group_label(label):
                errs.append(f"generic_group_label:{label}")

        if not seen_any:
            errs.append("no_nonempty_groups")

        missing = [rid for rid in ids_order if counts.get(rid, 0) == 0]
        duplicate = [rid for rid in ids_order if counts.get(rid, 0) > 1]
        if missing:
            errs.append("missing_ids:" + ",".join(missing[:12]))
        if duplicate:
            errs.append("duplicate_ids:" + ",".join(duplicate[:12]))
        return errs

    def _run_relation_grouping_with_repair(
        self,
        *,
        mode: str,
        node_id: str,
        items: Sequence[Dict[str, Any]],
        id_to_rel: Dict[str, str],
        parent_label: str = "",
    ) -> Tuple[Optional[List[Dict[str, Any]]], Dict[str, Any]]:
        if mode == "top":
            prompt = self._build_relation_grouping_top_prompt(node_id=node_id, items=items)
        else:
            prompt = self._build_relation_grouping_child_prompt(
                node_id=node_id,
                parent_label=parent_label,
                items=items,
            )
        attempts: List[Dict[str, Any]] = []
        raw_prev: Any = None
        item_ids = [str(rid) for rid in id_to_rel.keys() if str(rid).strip()]
        item_id_sample = item_ids[:12]
        for attempt_idx in range(max(0, int(getattr(self, "relation_grouping_repair_max_retry", 2))) + 1):
            if attempt_idx == 0:
                prompt_text = prompt
            else:
                prev_errors = attempts[-1].get("errors") or ["invalid_output"]
                prompt_text = self._build_relation_grouping_repair_prompt(
                    mode=mode,
                    node_id=node_id,
                    items=items,
                    previous_output=raw_prev,
                    errors=prev_errors,
                    parent_label=parent_label,
                )
            attempt_rec: Dict[str, Any] = {
                "attempt": attempt_idx + 1,
                "mode": str(mode or "").strip() or "top",
                "node_id": str(node_id or "").strip(),
                "parent_label": str(parent_label or "").strip(),
                "item_count": len(item_ids),
                "item_id_sample": list(item_id_sample),
                "prompt_chars": len(prompt_text),
                "prompt_preview": self._truncate_grouping_debug_text(prompt_text, limit=1200),
                "status": "",
                "errors": [],
            }
            prompt_tokens = self._prompt_token_count(prompt_text)
            if prompt_tokens is not None:
                attempt_rec["prompt_tokens"] = prompt_tokens
            if self._include_full_grouping_debug_text():
                attempt_rec["prompt_full"] = str(prompt_text or "")
            try:
                llm_t0 = time.perf_counter()
                raw = self.llm.invoke(prompt_text, temperature=0.0, expect_json=True)
                llm_duration_ms = (time.perf_counter() - llm_t0) * 1000.0
                self._profile_emit(
                    "grouping.llm_invoke",
                    level="trace",
                    callsite="group_spec_parse_loop",
                    node_id=str(node_id or "").strip(),
                    parent_label=str(parent_label or "").strip(),
                    prompt_chars=len(prompt_text),
                    prompt_tokens=prompt_tokens,
                    duration_ms=llm_duration_ms,
                )
            except Exception as exc:
                err = f"invoke_failed:{exc}"
                llm_duration_ms = (time.perf_counter() - llm_t0) * 1000.0
                self._profile_emit(
                    "grouping.llm_invoke",
                    level="trace",
                    callsite="group_spec_parse_loop",
                    node_id=str(node_id or "").strip(),
                    parent_label=str(parent_label or "").strip(),
                    prompt_chars=len(prompt_text),
                    prompt_tokens=prompt_tokens,
                    duration_ms=llm_duration_ms,
                    ok=False,
                    exception_type=exc.__class__.__name__,
                    exception_message=str(exc),
                )
                attempt_rec["status"] = "invoke_failed"
                attempt_rec["errors"] = [err]
                attempts.append(attempt_rec)
                self._emit_grouping_llm_call(
                    callsite="group_spec_parse_loop",
                    prompt_text=prompt_text,
                    prompt_tokens=prompt_tokens,
                    raw_output="",
                    duration_ms=llm_duration_ms,
                    ok=False,
                    attempt=attempt_idx + 1,
                    mode=str(mode or "").strip() or "top",
                    log_key=f"{mode}:{node_id}:{attempt_idx+1}",
                    node_id=str(node_id or "").strip(),
                    item_ids=item_ids,
                    parent_label=str(parent_label or "").strip(),
                    stage_kind=str(mode or "").strip() or "top",
                    errors=[err],
                    parse_ok=False,
                    validate_ok=False,
                    exception_type=exc.__class__.__name__,
                    exception_message=str(exc),
                )
                raw_prev = f"invoke_failed:{exc}"
                continue
            raw_prev = raw
            raw_txt = self._truncate_grouping_debug_text(raw)
            attempt_rec["raw_output_chars"] = len(str(raw or ""))
            attempt_rec["raw_output_preview"] = raw_txt
            if self._include_full_grouping_debug_text():
                attempt_rec["raw_output_full"] = str(raw or "")
            groups = self._parse_relation_group_specs(raw, id_to_rel=id_to_rel)
            if groups is None:
                attempt_rec["status"] = "parse_failed"
                attempt_rec["errors"] = ["parse_failed"]
                attempts.append(attempt_rec)
                self._emit_grouping_llm_call(
                    callsite="group_spec_parse_loop",
                    prompt_text=prompt_text,
                    prompt_tokens=prompt_tokens,
                    raw_output=raw,
                    duration_ms=llm_duration_ms,
                    ok=True,
                    attempt=attempt_idx + 1,
                    mode=str(mode or "").strip() or "top",
                    log_key=f"{mode}:{node_id}:{attempt_idx+1}",
                    node_id=str(node_id or "").strip(),
                    item_ids=item_ids,
                    parent_label=str(parent_label or "").strip(),
                    stage_kind=str(mode or "").strip() or "top",
                    errors=["parse_failed"],
                    parse_ok=False,
                    validate_ok=False,
                )
                continue
            parsed_labels: List[str] = []
            parsed_bucket_sizes: Dict[str, int] = {}
            for group in groups:
                if not isinstance(group, dict):
                    continue
                label = str(group.get("label") or "").strip() or f"group_{len(parsed_labels) + 1}"
                parsed_labels.append(label)
                parsed_bucket_sizes[label] = len(list(group.get("ids") or []))
            attempt_rec["parsed_group_count"] = len(parsed_labels)
            attempt_rec["parsed_labels"] = parsed_labels[:12]
            attempt_rec["parsed_bucket_sizes"] = parsed_bucket_sizes
            errors = self._validate_relation_group_specs(groups, item_ids=list(id_to_rel.keys()), mode=mode)
            attempt_rec["status"] = "ok" if not errors else "validate_failed"
            attempt_rec["errors"] = list(errors)
            attempts.append(attempt_rec)
            self._emit_grouping_llm_call(
                callsite="group_spec_parse_loop",
                prompt_text=prompt_text,
                prompt_tokens=prompt_tokens,
                raw_output=raw,
                duration_ms=llm_duration_ms,
                ok=True,
                attempt=attempt_idx + 1,
                mode=str(mode or "").strip() or "top",
                log_key=f"{mode}:{node_id}:{attempt_idx+1}",
                node_id=str(node_id or "").strip(),
                item_ids=item_ids,
                parent_label=str(parent_label or "").strip(),
                stage_kind=str(mode or "").strip() or "top",
                errors=list(errors),
                parse_ok=True,
                validate_ok=not bool(errors),
            )
            if not errors:
                return groups, {
                    "attempts": attempts,
                    "repaired": attempt_idx > 0,
                    "repair_count": attempt_idx,
                    "final_errors": [],
                }
        return None, {
            "attempts": attempts,
            "repaired": any(bool(a.get("attempt", 0) > 1) for a in attempts),
            "repair_count": max(0, len(attempts) - 1),
            "final_errors": list((attempts[-1].get("errors") if attempts else []) or ["classification_failed"]),
        }

    def _should_split_relation_group_bucket(
        self,
        ids: Sequence[str],
        *,
        depth_level: int,
        max_depth: int,
        item_by_id: Dict[str, Dict[str, Any]],
        label: str = "",
        weak_split_candidate: bool = False,
        previous_parse_failed: bool = False,
        parent_unresolved_ratio: float = 0.0,
        parent_avg_top_score: float = 0.0,
        sibling_overlap_max: float = 0.0,
        residual_rebucket_gain: int = 0,
    ) -> bool:
        leaf_budget = int(getattr(self, "relation_grouping_leaf_budget", 8))
        if depth_level >= max_depth:
            return False
        ids_clean = [str(rid).strip() for rid in ids if str(rid).strip()]
        if previous_parse_failed:
            return False
        if "unresolved" in str(label or "").strip().lower():
            return False
        if bool(weak_split_candidate):
            return False
        if float(parent_unresolved_ratio or 0.0) > float(getattr(self, "relation_grouping_child_split_unresolved_gate_ratio", 0.2)):
            return False
        if float(parent_avg_top_score or 0.0) < float(getattr(self, "relation_grouping_child_split_min_avg_score", 2.1)):
            return False
        if float(sibling_overlap_max or 0.0) > float(getattr(self, "relation_grouping_child_split_similarity_gate_threshold", 0.55)):
            return False
        if int(residual_rebucket_gain or 0) > 0 and int(residual_rebucket_gain or 0) < int(getattr(self, "relation_grouping_residual_rebucket_min_gain", 2)):
            return False
        if len(ids_clean) <= (2 * leaf_budget):
            return False
        return len(ids_clean) > leaf_budget

    def _record_assignment_stage(
        self,
        *,
        diagnostics: Optional[Dict[str, Any]],
        log_key: str,
        node_id: str,
        item_ids: Sequence[str],
        assignment_result: Dict[str, Any],
        bucket_state_snapshot: Optional[Sequence[Dict[str, Any]]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not isinstance(diagnostics, dict):
            return
        item_ids_clean = [str(rid).strip() for rid in item_ids if str(rid).strip()]
        summary = copy.deepcopy(assignment_result.get("assignment_score_summary") or {})
        bucket_score_summary = copy.deepcopy(assignment_result.get("bucket_score_summary") or {})
        bucket_overlap_summary = copy.deepcopy(assignment_result.get("bucket_overlap_summary") or {})
        bucket_similarity_summary = copy.deepcopy(assignment_result.get("bucket_similarity_summary") or {})
        residual_reason_counts = copy.deepcopy(assignment_result.get("residual_reason_counts") or {})
        assignment_config = copy.deepcopy(assignment_result.get("assignment_config") or {})
        run_diag = {
            "attempts": [
                {
                    "attempt": 1,
                    "mode": "deterministic_assignment",
                    "stage_kind": "deterministic_assignment",
                    "node_id": str(node_id or "").strip(),
                    "item_count": len(item_ids_clean),
                    "item_id_sample": item_ids_clean[:12],
                    "status": "ok",
                    "errors": [],
                    "assignment_score_summary": summary,
                    "assignment_config": assignment_config,
                    "bucket_score_summary": bucket_score_summary,
                    "bucket_overlap_summary": bucket_overlap_summary,
                    "bucket_similarity_summary": bucket_similarity_summary,
                    "residual_reason_counts": residual_reason_counts,
                    "ambiguous_ids": [
                        str(item.get("id") or "").strip()
                        for item in (assignment_result.get("ambiguous_items") or [])
                        if isinstance(item, dict) and str(item.get("id") or "").strip()
                    ],
                    "residual_ids": list(assignment_result.get("residual_ids") or []),
                    "resolved_by": "deterministic",
                    "bucket_state_snapshot": copy.deepcopy(list(bucket_state_snapshot or [])),
                }
            ],
            "repaired": False,
            "repair_count": 0,
            "final_errors": [],
        }
        if self._include_assignment_item_logs():
            run_diag["attempts"][0]["item_score_logs"] = copy.deepcopy(assignment_result.get("item_score_logs") or [])
        self._record_grouping_run_log(
            diagnostics=diagnostics,
            log_key=log_key,
            run_diag=run_diag,
            extra={"stage_kind": "deterministic_assignment", **(extra or {})},
        )

    def _discover_bucket_states(
        self,
        *,
        node_id: str,
        items: Sequence[Dict[str, Any]],
        item_by_id: Dict[str, Dict[str, Any]],
        id_to_rel: Dict[str, str],
        min_groups: int,
        max_groups: int,
        stage_kind: str,
        log_key: str,
        diagnostics: Optional[Dict[str, Any]],
        temp_id_factory,
        parent_label: str = "",
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        item_ids = [str(item.get("id") or "").strip() for item in items if isinstance(item, dict) and str(item.get("id") or "").strip()]
        if not item_ids:
            return [], {"final_errors": ["no_relation_ids"], "repair_count": 0, "repaired": False}
        effective_min = min(max(1, int(min_groups)), len(item_ids))
        effective_max = max(effective_min, min(max(1, int(max_groups)), len(item_ids)))
        if stage_kind == "residual_split":
            prompt_text = self._build_residual_bucket_discovery_prompt(
                node_id=node_id,
                items=items,
                min_groups=effective_min,
                max_groups=effective_max,
                parent_label=parent_label,
            )
        elif stage_kind == "child_split":
            prompt_text = self._build_relation_grouping_child_prompt(
                node_id=node_id,
                parent_label=parent_label,
                items=items,
                min_groups=effective_min,
                max_groups=effective_max,
            )
        else:
            prompt_text = self._build_relation_grouping_top_init_prompt(
                node_id=node_id,
                items=items,
                min_groups=effective_min,
                max_groups=effective_max,
            )
        parsed, run_diag = self._run_incremental_grouping_stage_with_repair(
            mode=stage_kind,
            log_key=log_key,
            node_id=str(node_id),
            item_ids=item_ids,
            prompt_text=prompt_text,
            parser=lambda raw, valid_ids=set(item_ids), rel_map=dict(id_to_rel), eff_max=effective_max: self._parse_and_prepare_bucket_specs(
                raw,
                valid_ids=valid_ids,
                id_to_rel=rel_map,
                max_groups=eff_max,
            ),
            validator=lambda specs, valid_ids_local=item_ids, eff_min=effective_min, eff_max=effective_max, allow_under=(stage_kind == "child_split"): self._validate_bucket_specs(
                specs,
                valid_ids=valid_ids_local,
                min_groups=eff_min,
                max_groups=eff_max,
                allow_under_min=allow_under,
            ),
            diagnostics=diagnostics,
            extra_log={
                "stage_kind": str(stage_kind or "").strip() or "bucket_discovery",
                "parent_label": str(parent_label or "").strip(),
            },
        )
        states: List[Dict[str, Any]] = []
        if isinstance(parsed, list):
            for spec in parsed:
                if not isinstance(spec, dict):
                    continue
                states.append(
                    self._build_bucket_category_state(
                        temp_id=temp_id_factory(),
                        spec=spec,
                        id_to_rel=id_to_rel,
                        item_by_id=item_by_id,
                    )
                )
            self._annotate_grouping_run_log(
                diagnostics=diagnostics,
                log_key=log_key,
                updates={
                    "bucket_specs": [
                        {
                            "bucket_id": str(spec.get("bucket_id") or "").strip(),
                            "label": str(spec.get("label") or "").strip(),
                            "anchor_ids": list(spec.get("anchor_ids") or []),
                            "negative_cues": list(spec.get("negative_cues") or []),
                        }
                        for spec in parsed
                        if isinstance(spec, dict)
                    ],
                },
            )
        return states, run_diag

    def _snapshot_bucket_states_for_assignment(
        self,
        category_states: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for state in category_states or []:
            if not isinstance(state, dict):
                continue
            bucket_id = str(state.get("temp_id") or "").strip()
            if not bucket_id:
                continue
            out.append(
                {
                    "bucket_id": bucket_id,
                    "label": str(state.get("label") or "").strip() or bucket_id,
                    "description": str(state.get("description") or "").strip() or str(state.get("label") or "").strip() or bucket_id,
                    "member_count_before": int(state.get("member_count") or 0),
                    "anchors": [str(rel).strip() for rel in (state.get("anchor_relations") or []) if str(rel).strip()][:3],
                    "negative_cues": [str(x).strip() for x in (state.get("negative_cues") or []) if str(x).strip()][:4],
                }
            )
        return out

    def _resolve_ambiguous_items(
        self,
        *,
        node_id: str,
        ambiguous_items: Sequence[Dict[str, Any]],
        category_states: Sequence[Dict[str, Any]],
        diagnostics: Optional[Dict[str, Any]],
        log_key_prefix: str,
        id_to_rel: Dict[str, str],
    ) -> List[str]:
        if not ambiguous_items:
            return []
        batch_size = min(4, max(1, int(getattr(self, "relation_grouping_ambiguous_batch_size", 3))))
        valid_bucket_ids = [
            str(state.get("temp_id") or "").strip()
            for state in category_states or []
            if isinstance(state, dict) and str(state.get("temp_id") or "").strip()
        ]
        residual_ids: List[str] = []
        for batch_idx, start in enumerate(range(0, len(ambiguous_items), batch_size), 1):
            batch = [item for item in ambiguous_items[start:start + batch_size] if isinstance(item, dict)]
            batch_ids = [str(item.get("id") or "").strip() for item in batch if str(item.get("id") or "").strip()]
            if not batch_ids:
                continue
            log_key = f"{log_key_prefix}__ambiguous_{batch_idx:02d}"
            parsed, _run_diag = self._run_incremental_grouping_stage_with_repair(
                mode="ambiguous_resolve",
                log_key=log_key,
                node_id=str(node_id),
                item_ids=batch_ids,
                prompt_text=self._build_ambiguous_assignment_prompt(
                    node_id=str(node_id),
                    candidate_states=category_states,
                    ambiguous_items=batch,
                ),
                parser=lambda raw, valid_ids=set(batch_ids), valid_buckets=set(valid_bucket_ids): self._parse_ambiguous_assignment_response(
                    raw,
                    valid_ids=valid_ids,
                    valid_bucket_ids=valid_buckets,
                ),
                validator=lambda parsed_obj, target_ids=batch_ids, valid_buckets=valid_bucket_ids: self._validate_ambiguous_assignment_response(
                    parsed_obj,
                    ambiguous_ids=target_ids,
                    valid_bucket_ids=valid_buckets,
                ),
                diagnostics=diagnostics,
                extra_log={
                    "stage_kind": "ambiguous_resolve",
                    "ambiguous_ids": list(batch_ids),
                    "ambiguous_batch_size": len(batch_ids),
                },
            )
            if not isinstance(parsed, dict):
                residual_ids.extend(batch_ids)
                self._mark_grouping_run_log_fallback(
                    diagnostics=diagnostics,
                    log_key=log_key,
                    fallback_level="ambiguous_to_residual",
                    extra={"fell_to_unresolved_ids": list(batch_ids)},
                )
                continue
            parsed_ids = {
                str(rec.get("id") or "").strip()
                for rec in (parsed.get("decisions") or [])
                if isinstance(rec, dict) and str(rec.get("id") or "").strip()
            }
            missing_ids_after_parse = [rid for rid in batch_ids if rid not in parsed_ids]
            self._annotate_grouping_run_log(
                diagnostics=diagnostics,
                log_key=log_key,
                updates={
                    "deduped_decision_count": int(parsed.get("_deduped_decision_count") or 0),
                    "missing_decision_ids_after_parse": list(missing_ids_after_parse),
                },
            )
            assignments, batch_residual = self._apply_ambiguous_decisions(
                category_states=category_states,
                parsed=parsed,
            )
            self._merge_assignment_into_states(category_states, assignments, id_to_rel=id_to_rel)
            resolved_missing_ids: Set[str] = set()
            missing_retry_ids = list(missing_ids_after_parse)
            if missing_retry_ids:
                retry_batch = [item for item in batch if str(item.get("id") or "").strip() in set(missing_retry_ids)]
                retry_log_key = f"{log_key}__retry_missing"
                retry_parsed, _retry_diag = self._run_incremental_grouping_stage_with_repair(
                    mode="ambiguous_resolve",
                    log_key=retry_log_key,
                    node_id=str(node_id),
                    item_ids=missing_retry_ids,
                    prompt_text=self._build_ambiguous_assignment_prompt(
                        node_id=str(node_id),
                        candidate_states=category_states,
                        ambiguous_items=retry_batch,
                    ),
                    parser=lambda raw, valid_ids=set(missing_retry_ids), valid_buckets=set(valid_bucket_ids): self._parse_ambiguous_assignment_response(
                        raw,
                        valid_ids=valid_ids,
                        valid_bucket_ids=valid_buckets,
                    ),
                    validator=lambda parsed_obj, target_ids=missing_retry_ids, valid_buckets=valid_bucket_ids: self._validate_ambiguous_assignment_response(
                        parsed_obj,
                        ambiguous_ids=target_ids,
                        valid_bucket_ids=valid_buckets,
                    ),
                    diagnostics=diagnostics,
                    extra_log={
                        "stage_kind": "ambiguous_resolve",
                        "ambiguous_ids": list(missing_retry_ids),
                        "ambiguous_batch_size": len(missing_retry_ids),
                    },
                )
                self._annotate_grouping_run_log(
                    diagnostics=diagnostics,
                    log_key=log_key,
                    updates={
                        "missing_decision_retry_ids": list(missing_retry_ids),
                    },
                )
                if isinstance(retry_parsed, dict):
                    retry_assignments, retry_residual = self._apply_ambiguous_decisions(
                        category_states=category_states,
                        parsed=retry_parsed,
                    )
                    self._merge_assignment_into_states(category_states, retry_assignments, id_to_rel=id_to_rel)
                    residual_ids.extend(retry_residual)
                    resolved_missing_ids = {
                        str(rec.get("id") or "").strip()
                        for rec in (retry_parsed.get("decisions") or [])
                        if isinstance(rec, dict) and str(rec.get("id") or "").strip()
                    }
                else:
                    residual_ids.extend(missing_retry_ids)
            residual_ids.extend(batch_residual)
            still_missing_ids = [rid for rid in missing_ids_after_parse if rid not in resolved_missing_ids]
            residual_ids.extend(still_missing_ids)
            self._annotate_grouping_run_log(
                diagnostics=diagnostics,
                log_key=log_key,
                updates={
                    "resolved_by": "llm_tiebreak",
                    "fell_to_unresolved_ids": list(self._normalize_grouping_ids(batch_residual + still_missing_ids)),
                },
            )
        return self._normalize_grouping_ids(residual_ids)

    def _assign_items_to_bucket_states(
        self,
        *,
        node_id: str,
        items: Sequence[Dict[str, Any]],
        category_states: Sequence[Dict[str, Any]],
        id_to_rel: Dict[str, str],
        diagnostics: Optional[Dict[str, Any]],
        log_key_prefix: str,
        extra_log: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        item_ids = [str(item.get("id") or "").strip() for item in items if isinstance(item, dict) and str(item.get("id") or "").strip()]
        if not item_ids:
            return []
        bucket_state_snapshot = self._snapshot_bucket_states_for_assignment(category_states)
        assignment_result = self._build_assignment_result(items=items, category_states=category_states)
        self._merge_assignment_into_states(category_states, assignment_result.get("assignments") or {}, id_to_rel=id_to_rel)
        self._record_assignment_stage(
            diagnostics=diagnostics,
            log_key=log_key_prefix,
            node_id=str(node_id),
            item_ids=item_ids,
            assignment_result=assignment_result,
            bucket_state_snapshot=bucket_state_snapshot,
            extra=extra_log,
        )
        self._apply_bucket_assignment_stats(
            category_states,
            assignment_result.get("bucket_score_summary") or {},
        )
        residual_ids = list(assignment_result.get("residual_ids") or [])
        ambiguous_items = [item for item in (assignment_result.get("ambiguous_items") or []) if isinstance(item, dict)]
        if ambiguous_items:
            residual_ids.extend(
                self._resolve_ambiguous_items(
                    node_id=str(node_id),
                    ambiguous_items=ambiguous_items,
                    category_states=category_states,
                    diagnostics=diagnostics,
                    log_key_prefix=log_key_prefix,
                    id_to_rel=id_to_rel,
                )
            )
        return self._normalize_grouping_ids(residual_ids)

    def _build_specs_from_category_states(
        self,
        *,
        category_states: Sequence[Dict[str, Any]],
        unresolved_ids: Sequence[str],
        id_to_rel: Dict[str, str],
        item_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        specs: List[Dict[str, Any]] = []
        for state in category_states or []:
            if not isinstance(state, dict):
                continue
            ids = [str(rid).strip() for rid in (state.get("member_ids") or []) if str(rid).strip() and rid in id_to_rel]
            if not ids:
                continue
            ordered_ids = self._order_member_ids_for_bucket_state(
                state=state,
                member_ids=ids,
                item_by_id=item_by_id or {},
                id_to_rel=id_to_rel,
            )
            specs.append(
                {
                    "label": str(state.get("label") or "").strip() or "Group",
                    "description": str(state.get("description") or "").strip() or str(state.get("label") or "").strip() or "Group",
                    "ids": ordered_ids or ids,
                    "children": [],
                    "_no_split": bool(state.get("unresolved")),
                    "_weak_split_candidate": bool(state.get("_weak_split_candidate")),
                    "_avg_assigned_score": float(state.get("_avg_assigned_score") or 0.0),
                    "_bucket_overlap_max": float(state.get("_bucket_overlap_max") or 0.0),
                    "_residual_rebucket_gain": int(state.get("_residual_rebucket_gain") or 0),
                    "_anchor_ids": self._normalize_grouping_ids(state.get("anchor_ids") or []),
                    "_negative_cues": [str(x).strip() for x in (state.get("negative_cues") or []) if str(x).strip()][:4],
                }
            )
        unresolved_spec = self._build_unresolved_group_spec(
            ids=[str(rid).strip() for rid in unresolved_ids if str(rid).strip() and rid in id_to_rel],
            description="relations that could not be grouped reliably",
        )
        if isinstance(unresolved_spec, dict):
            specs.append(unresolved_spec)
        return specs

    def _build_relation_group_spec_tree(
        self,
        *,
        node_id: str,
        items: Sequence[Dict[str, Any]],
        item_by_id: Dict[str, Dict[str, Any]],
        depth_level: int,
        max_depth: int,
        mode: str,
        parent_label: str = "",
        diagnostics: Optional[Dict[str, Any]] = None,
        parent_path: str = "",
    ) -> Tuple[Optional[List[Dict[str, Any]]], Dict[str, Any]]:
        id_to_rel = {
            str(item.get("id")): str(item.get("relation"))
            for item in items
            if isinstance(item, dict) and item.get("id")
        }
        run_key = str(parent_path or "__top__")
        meta = {"repaired": False, "repair_count": 0, "final_errors": []}
        if not id_to_rel:
            meta["final_errors"] = ["no_relation_ids"]
            return None, meta

        item_list = [item_by_id[rid] for rid in id_to_rel.keys() if rid in item_by_id]
        shuffled_items = self._shuffle_relation_grouping_items(item_list)
        chunk_size = max(1, int(getattr(self, "relation_grouping_chunk_size", 50)))
        chunks = [shuffled_items[i:i + chunk_size] for i in range(0, len(shuffled_items), chunk_size)] or [list(shuffled_items)]
        if depth_level <= 1:
            discovery_size = min(len(shuffled_items), max(1, int(getattr(self, "relation_grouping_discovery_sample_size", 24))))
        else:
            discovery_size = min(
                len(shuffled_items),
                max(1, int(getattr(self, "relation_grouping_child_discovery_sample_size", 12))),
            )
        discovery_items = list(shuffled_items[:discovery_size]) if shuffled_items else []

        if depth_level <= 1:
            min_groups = int(getattr(self, "relation_grouping_top_min_groups", 4))
            max_groups = int(getattr(self, "relation_grouping_top_max_groups", 8))
        else:
            min_groups = int(getattr(self, "relation_grouping_child_min_groups", 2))
            max_groups = int(getattr(self, "relation_grouping_child_max_groups", 5))

        next_cat_idx = 1

        def _new_temp_id() -> str:
            nonlocal next_cat_idx
            temp_id = f"grp_{depth_level:02d}_{next_cat_idx:02d}"
            next_cat_idx += 1
            return temp_id

        stage_kind = "bucket_discovery" if depth_level <= 1 else "child_split"
        def _run_assignment_pass(
            *,
            pass_log_key: str,
            pass_min_groups: int,
            pass_max_groups: int,
            pass_extra_log: Optional[Dict[str, Any]] = None,
        ) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[str]]:
            category_states_local, run_diag_local = self._discover_bucket_states(
                node_id=str(node_id),
                items=discovery_items,
                item_by_id=item_by_id,
                id_to_rel=id_to_rel,
                min_groups=pass_min_groups,
                max_groups=pass_max_groups,
                stage_kind=stage_kind,
                log_key=pass_log_key,
                diagnostics=diagnostics,
                temp_id_factory=_new_temp_id,
                parent_label=parent_label,
            )
            meta_local = {
                "repaired": bool(run_diag_local.get("repaired")),
                "repair_count": int(run_diag_local.get("repair_count") or 0),
                "final_errors": list(run_diag_local.get("final_errors") or []),
            }
            if diagnostics is not None:
                self._annotate_grouping_run_log(
                    diagnostics=diagnostics,
                    log_key=pass_log_key,
                    updates={
                        "mode": str(mode or "").strip() or "top",
                        "depth_level": int(depth_level),
                        "parent_label": str(parent_label or "").strip(),
                        "item_count": len(id_to_rel),
                        "item_id_sample": [str(rid) for rid in list(id_to_rel.keys())[:12] if str(rid).strip()],
                        "child_sample_size": int(discovery_size) if depth_level > 1 else 0,
                        **(pass_extra_log or {}),
                    },
                )
            if not category_states_local:
                return [], meta_local, list(id_to_rel.keys())
            unresolved_ids_local: List[str] = []
            for chunk_idx, chunk_items in enumerate(chunks, 1):
                residual_ids = self._assign_items_to_bucket_states(
                    node_id=str(node_id),
                    items=chunk_items,
                    category_states=category_states_local,
                    id_to_rel=id_to_rel,
                    diagnostics=diagnostics,
                    log_key_prefix=f"{pass_log_key}__assign_{chunk_idx:03d}",
                    extra_log={
                        "chunk_idx": int(chunk_idx),
                        "depth_level": int(depth_level),
                        "parent_label": str(parent_label or "").strip(),
                        **(pass_extra_log or {}),
                    },
                )
                for rid in residual_ids:
                    if rid not in unresolved_ids_local:
                        unresolved_ids_local.append(rid)
            return category_states_local, meta_local, unresolved_ids_local

        category_states, meta, unresolved_ids = _run_assignment_pass(
            pass_log_key=run_key,
            pass_min_groups=min_groups,
            pass_max_groups=max_groups,
        )
        if not category_states:
            unresolved_spec = self._build_unresolved_group_spec(
                ids=list(id_to_rel.keys()),
                description=f"relations from {parent_label or node_id} that could not be bucketed",
            )
            return ([unresolved_spec] if isinstance(unresolved_spec, dict) else None), meta

        unresolved_ratio = float(len(unresolved_ids)) / float(max(1, len(id_to_rel)))
        concrete_bucket_count = len([state for state in category_states if isinstance(state, dict) and not state.get("unresolved")])
        if stage_kind == "child_split" and concrete_bucket_count < max(1, int(min_groups)):
            avg_scores = [
                float(state.get("_avg_assigned_score") or 0.0)
                for state in category_states
                if isinstance(state, dict)
            ]
            avg_score = float(sum(avg_scores) / len(avg_scores)) if avg_scores else 0.0
            accept_under_min = bool(avg_score >= float(getattr(self, "relation_grouping_child_split_min_avg_score", 2.1)) and unresolved_ratio <= 0.2)
            self._annotate_grouping_run_log(
                diagnostics=diagnostics,
                log_key=run_key,
                updates={
                    "accepted_under_min_bucket_count": bool(accept_under_min),
                    "child_parent_avg_top_score": avg_score,
                    "unresolved_ratio": unresolved_ratio,
                },
            )
            if not accept_under_min:
                meta["final_errors"] = list(meta.get("final_errors") or []) + [f"too_few_buckets:{concrete_bucket_count}<{int(min_groups)}"]
                unresolved_spec = self._build_unresolved_group_spec(
                    ids=list(id_to_rel.keys()),
                    description=f"relations from {parent_label or node_id} that could not be split confidently",
                )
                return ([unresolved_spec] if isinstance(unresolved_spec, dict) else None), meta
        if self._is_grouping_unstable(unresolved_count=len(unresolved_ids), total_count=len(id_to_rel)):
            self._annotate_grouping_run_log(
                diagnostics=diagnostics,
                log_key=run_key,
                updates={
                    "grouping_unstable": True,
                    "grouping_unstable_reason": "large_unresolved_bucket",
                    "unresolved_ratio": unresolved_ratio,
                },
            )
            if concrete_bucket_count > 3:
                retry_max_groups = max(3, concrete_bucket_count - 1)
                retry_min_groups = min(retry_max_groups, max(2, min_groups))
                retry_states, retry_meta, retry_unresolved_ids = _run_assignment_pass(
                    pass_log_key=f"{run_key}__fewer_buckets",
                    pass_min_groups=retry_min_groups,
                    pass_max_groups=retry_max_groups,
                    pass_extra_log={"retry_with_fewer_buckets": True},
                )
                retry_ratio = float(len(retry_unresolved_ids)) / float(max(1, len(id_to_rel)))
                if retry_states and (
                    len(retry_unresolved_ids) < len(unresolved_ids)
                    or retry_ratio < unresolved_ratio
                ):
                    category_states = retry_states
                    meta = retry_meta
                    unresolved_ids = retry_unresolved_ids
                    unresolved_ratio = retry_ratio
                    self._annotate_grouping_run_log(
                        diagnostics=diagnostics,
                        log_key=run_key,
                        updates={
                            "retry_with_fewer_buckets": True,
                            "unresolved_ratio": unresolved_ratio,
                        },
                    )

        residual_round = 0
        previous_unresolved_count = len(unresolved_ids)
        while unresolved_ids and self._should_trigger_residual_split(
            residual_count=len(unresolved_ids),
            total_count=len(id_to_rel),
            current_bucket_count=len([state for state in category_states if isinstance(state, dict) and not state.get("unresolved")]),
            max_groups=max_groups,
            depth_level=depth_level,
            max_depth=max_depth,
        ):
            residual_round += 1
            residual_items = [item_by_id[rid] for rid in unresolved_ids if rid in item_by_id]
            if len(residual_items) < 2:
                break
            split_min = 2
            split_max = min(4, len(residual_items))
            new_states, split_diag = self._discover_bucket_states(
                node_id=str(node_id),
                items=residual_items,
                item_by_id=item_by_id,
                id_to_rel=id_to_rel,
                min_groups=split_min,
                max_groups=split_max,
                stage_kind="residual_split",
                log_key=f"{run_key}__residual_split_{residual_round:02d}",
                diagnostics=diagnostics,
                temp_id_factory=_new_temp_id,
                parent_label=parent_label or "Residual",
            )
            if not new_states:
                self._mark_grouping_run_log_fallback(
                    diagnostics=diagnostics,
                    log_key=f"{run_key}__residual_split_{residual_round:02d}",
                    fallback_level="residual_to_unresolved",
                    extra={"fell_to_unresolved_ids": list(unresolved_ids)},
                )
                break
            self._annotate_grouping_run_log(
                diagnostics=diagnostics,
                log_key=f"{run_key}__residual_split_{residual_round:02d}",
                updates={"residual_rebucket_attempted": True},
            )
            reassigned_residual = self._assign_items_to_bucket_states(
                node_id=str(node_id),
                items=residual_items,
                category_states=new_states,
                id_to_rel=id_to_rel,
                diagnostics=diagnostics,
                log_key_prefix=f"{run_key}__residual_rebucket_assign_{residual_round:02d}",
                extra_log={
                    "stage_kind": "deterministic_assignment",
                    "depth_level": int(depth_level),
                    "parent_label": str(parent_label or "").strip(),
                    "residual_round": int(residual_round),
                },
            )
            gain = previous_unresolved_count - len(reassigned_residual)
            self._apply_bucket_assignment_stats(
                new_states,
                {
                    str(state.get("temp_id") or "").strip(): {
                        "avg_assigned_score": float(state.get("_avg_assigned_score") or 0.0),
                        "bucket_overlap_summary": {
                            "max_anchor_jaccard": float(state.get("_bucket_overlap_max") or 0.0),
                            "high_overlap": bool(state.get("_weak_split_candidate")),
                        },
                    }
                    for state in new_states
                    if isinstance(state, dict) and str(state.get("temp_id") or "").strip()
                },
                residual_gain=gain,
            )
            new_states = [state for state in new_states if isinstance(state, dict) and list(state.get("member_ids") or [])]
            category_states.extend(new_states)
            unresolved_ids = list(reassigned_residual)
            self._annotate_grouping_run_log(
                diagnostics=diagnostics,
                log_key=f"{run_key}__residual_split_{residual_round:02d}",
                updates={
                    "residual_rebucket_bucket_count": len(new_states),
                    "residual_rebucket_gain": int(gain),
                    "final_unresolved_from_residual_count": len(unresolved_ids),
                },
            )
            if len(unresolved_ids) >= previous_unresolved_count or gain < int(getattr(self, "relation_grouping_residual_rebucket_min_gain", 2)):
                break
            previous_unresolved_count = len(unresolved_ids)

        final_unresolved_ratio = float(len(unresolved_ids)) / float(max(1, len(id_to_rel)))
        if self._is_grouping_unstable(unresolved_count=len(unresolved_ids), total_count=len(id_to_rel)):
            self._annotate_grouping_run_log(
                diagnostics=diagnostics,
                log_key=run_key,
                updates={
                    "grouping_unstable": True,
                    "grouping_unstable_reason": "unresolved_leaf_retained",
                    "unresolved_ratio": final_unresolved_ratio,
                },
            )

        diagnostics_bucket = diagnostics.setdefault("bucket_sizes", {}) if isinstance(diagnostics, dict) else {}
        if isinstance(diagnostics_bucket, dict):
            for state in category_states:
                if not isinstance(state, dict):
                    continue
                diagnostics_bucket[str(state.get("label") or state.get("temp_id") or "Group")] = int(state.get("member_count") or 0)

        specs = self._build_specs_from_category_states(
            category_states=category_states,
            unresolved_ids=unresolved_ids,
            id_to_rel=id_to_rel,
            item_by_id=item_by_id,
        )

        out_specs: List[Dict[str, Any]] = []
        for spec in specs:
            if not isinstance(spec, dict):
                continue
            ids = [str(rid).strip() for rid in (spec.get("ids") or []) if str(rid).strip() and rid in item_by_id]
            label = str(spec.get("label") or "").strip() or (parent_label or "Group")
            child_path = f"{parent_path}/{label}" if parent_path else label
            prior_child_meta = ((diagnostics or {}).get("child_repairs") or {}).get(child_path) if isinstance(diagnostics, dict) else None
            previous_parse_failed = any(
                str(err).strip() == "parse_failed"
                for err in (prior_child_meta.get("final_errors") or [])
            ) if isinstance(prior_child_meta, dict) else False
            should_split = (not bool(spec.get("_no_split"))) and self._should_split_relation_group_bucket(
                ids,
                depth_level=depth_level,
                max_depth=max_depth,
                item_by_id=item_by_id,
                label=label,
                weak_split_candidate=bool(spec.get("_weak_split_candidate")),
                previous_parse_failed=previous_parse_failed,
                parent_unresolved_ratio=final_unresolved_ratio,
                parent_avg_top_score=float(spec.get("_avg_assigned_score") or 0.0),
                sibling_overlap_max=float(spec.get("_bucket_overlap_max") or 0.0),
                residual_rebucket_gain=int(spec.get("_residual_rebucket_gain") or 0),
            )
            skip_reason = ""
            if not should_split:
                if bool(spec.get("_no_split")):
                    skip_reason = "no_split_bucket"
                elif previous_parse_failed:
                    skip_reason = "previous_parse_failed"
                elif "unresolved" in label.lower():
                    skip_reason = "unresolved_parent"
                elif final_unresolved_ratio > float(getattr(self, "relation_grouping_child_split_unresolved_gate_ratio", 0.2)):
                    skip_reason = "parent_unresolved_ratio_high"
                elif float(spec.get("_avg_assigned_score") or 0.0) < float(getattr(self, "relation_grouping_child_split_min_avg_score", 2.1)):
                    skip_reason = "child_parent_avg_top_score_low"
                elif bool(spec.get("_weak_split_candidate")):
                    skip_reason = "weak_bucket_overlap"
                elif float(spec.get("_bucket_overlap_max") or 0.0) > float(getattr(self, "relation_grouping_child_split_similarity_gate_threshold", 0.55)):
                    skip_reason = "child_split_similarity_blocked"
                elif int(spec.get("_residual_rebucket_gain") or 0) > 0 and int(spec.get("_residual_rebucket_gain") or 0) < int(getattr(self, "relation_grouping_residual_rebucket_min_gain", 2)):
                    skip_reason = "child_split_residual_blocked"
                elif len(ids) <= (2 * int(getattr(self, "relation_grouping_leaf_budget", 8))):
                    skip_reason = "bucket_too_small_for_child_split"
                else:
                    skip_reason = "leaf_or_max_depth"
            if diagnostics is not None:
                diagnostics.setdefault("split_attempts", []).append(
                    {
                        "path": child_path,
                        "depth": int(depth_level),
                        "bucket_size": len(ids),
                        "should_split": bool(should_split),
                        "child_split_skipped": not bool(should_split),
                        "child_split_skip_reason": skip_reason,
                        "child_parent_avg_top_score": float(spec.get("_avg_assigned_score") or 0.0),
                        "child_split_effective_gain": int(spec.get("_residual_rebucket_gain") or 0),
                    }
                )
            if not should_split:
                out_specs.append(spec)
                continue
            diagnostics.setdefault("child_split_parent_labels", []).append(child_path)
            child_items = [item_by_id[rid] for rid in ids if rid in item_by_id]
            child_specs, child_meta = self._build_relation_group_spec_tree(
                node_id=node_id,
                items=child_items,
                item_by_id=item_by_id,
                depth_level=depth_level + 1,
                max_depth=max_depth,
                mode="child",
                parent_label=label,
                diagnostics=diagnostics,
                parent_path=child_path,
            )
            if diagnostics is not None:
                diagnostics.setdefault("child_repairs", {})[child_path] = copy.deepcopy(child_meta)
            spec_copy = copy.deepcopy(spec)
            if isinstance(child_specs, list) and child_specs:
                spec_copy["children"] = child_specs
            else:
                unresolved_child = self._build_unresolved_group_spec(
                    ids=ids,
                    description=f"relations from {label} that failed child split",
                )
                if isinstance(unresolved_child, dict):
                    spec_copy["children"] = [unresolved_child]
                else:
                    spec_copy["_no_split"] = True
            out_specs.append(spec_copy)
        return out_specs, meta

    def _build_grouped_metadata_from_specs(
        self,
        *,
        id_to_rel: Dict[str, str],
        top_specs: Sequence[Dict[str, Any]],
        diagnostics: Optional[Dict[str, Any]] = None,
        item_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        ids_order = list(id_to_rel.keys())
        cat_to_rels: Dict[str, List[str]] = {}
        category_depth: Dict[str, int] = {}
        groups: List[Dict[str, Any]] = []
        display_items: List[str] = []
        top_category_ids: List[str] = []
        visible_category_ids: List[str] = []
        child_order: Dict[str, List[str]] = {}
        category_children_recursive: Dict[str, List[str]] = {}
        category_parent: Dict[str, str] = {}
        category_render_mode: Dict[str, str] = {}
        category_labels: Dict[str, str] = {}
        leaf_category_ids: List[str] = []
        unresolved_relation_ids: List[str] = []
        paged_parent_ids: List[str] = []
        page_children: Dict[str, List[str]] = {}
        page_parent: Dict[str, str] = {}
        page_index: Dict[str, int] = {}
        page_total: Dict[str, int] = {}
        page_to_rels: Dict[str, List[str]] = {}
        page_mode_reason: Dict[str, str] = {}
        page_browse_order: Dict[str, List[str]] = {}
        page_parent_sizes: Dict[str, int] = {}
        page_ranked_rel_samples: Dict[str, List[str]] = {}
        split_attempts = list((diagnostics or {}).get("split_attempts") or []) if isinstance(diagnostics, dict) else []
        split_attempts_by_path = {
            str(rec.get("path") or "").strip(): rec
            for rec in split_attempts
            if isinstance(rec, dict) and str(rec.get("path") or "").strip()
        }

        def _sample(rels: Sequence[str]) -> str:
            vals = [str(r) for r in rels if str(r).strip()]
            return ", ".join(vals[:2]) if vals else "-"

        def _walk(
            specs: Sequence[Dict[str, Any]],
            *,
            prefix: str = "",
            depth_level: int = 1,
            parent_id: str = "",
            parent_path: str = "",
        ) -> List[Dict[str, Any]]:
            out: List[Dict[str, Any]] = []
            for idx, spec in enumerate(specs, 1):
                if not isinstance(spec, dict):
                    continue
                ids = [rid for rid in (spec.get("ids") or []) if rid in id_to_rel]
                if not ids:
                    continue
                cid = f"{prefix}.{idx:02d}" if prefix else f"cat_{idx:02d}"
                label = str(spec.get("label") or "").strip() or f"Group {idx}"
                description = str(spec.get("description") or "").strip() or label
                members = [id_to_rel[rid] for rid in ids]
                bucket_path = f"{parent_path}/{label}" if parent_path else label
                child_specs = _walk(
                    spec.get("children") or [],
                    prefix=cid,
                    depth_level=depth_level + 1,
                    parent_id=cid,
                    parent_path=bucket_path,
                )
                child_ids = [str(child.get("category_id") or "").strip() for child in child_specs if isinstance(child, dict)]
                member_count = len(members)
                leaf_budget = int(getattr(self, "relation_grouping_leaf_budget", 8))
                split_meta = split_attempts_by_path.get(bucket_path)
                paged_mode = False
                paged_reason = ""
                ordered_member_ids = [str(rid).strip() for rid in (spec.get("ids") or []) if str(rid).strip() in id_to_rel]
                if not child_ids:
                    paged_reason = self._page_mode_reason_for_spec(
                        label=label,
                        member_count=member_count,
                        leaf_budget=leaf_budget,
                        spec=spec,
                        split_meta=split_meta,
                    )
                    paged_mode = self._should_use_paged_mode_for_spec(
                        label=label,
                        member_count=member_count,
                        leaf_budget=leaf_budget,
                        spec=spec,
                        split_meta=split_meta,
                    )
                node = {
                    "category_id": cid,
                    "label": label,
                    "description": description,
                    "members": members,
                    "children": child_specs,
                    "depth": int(depth_level),
                    "is_leaf": not bool(child_ids),
                    "render_mode": "relations" if not child_ids else "groups",
                    "paged_mode": bool(paged_mode),
                }
                out.append(node)
                cat_to_rels[cid] = list(members)
                category_depth[cid] = int(depth_level)
                category_parent[cid] = str(parent_id or "")
                child_order[cid] = child_ids
                category_render_mode[cid] = "pages" if paged_mode else ("relations" if not child_ids else "groups")
                category_labels[cid] = label
                if label.strip().lower() == "unresolved":
                    unresolved_relation_ids.extend([str(rid).strip() for rid in ids if str(rid).strip()])
                if not child_ids:
                    if paged_mode:
                        rank_ids = self._rank_relation_ids_for_page(
                            member_ids=ordered_member_ids,
                            label=label,
                            description=description,
                            anchor_ids=spec.get("_anchor_ids") or [],
                            negative_cues=spec.get("_negative_cues") or [],
                            item_by_id=item_by_id,
                            id_to_rel=id_to_rel,
                        )
                        page_size = max(1, int(getattr(self, "relation_grouping_leaf_budget", 8)))
                        page_count = (len(rank_ids) + page_size - 1) // page_size
                        width = max(2, len(str(max(1, page_count))))
                        page_ids: List[str] = []
                        page_parent_sizes[cid] = int(len(rank_ids))
                        page_ranked_rel_samples[cid] = [id_to_rel[rid] for rid in rank_ids[:6] if rid in id_to_rel]
                        for page_no, start in enumerate(range(0, len(rank_ids), page_size), 1):
                            page_cid = f"{cid}.p{page_no:0{width}d}"
                            page_ids.append(page_cid)
                            page_rel_ids = rank_ids[start:start + page_size]
                            page_rels = [id_to_rel[rid] for rid in page_rel_ids if rid in id_to_rel]
                            cat_to_rels[page_cid] = list(page_rels)
                            category_depth[page_cid] = int(depth_level + 1)
                            category_parent[page_cid] = cid
                            child_order[page_cid] = []
                            category_render_mode[page_cid] = "relations"
                            category_labels[page_cid] = f"Page {page_no}/{page_count}"
                            leaf_category_ids.append(page_cid)
                            page_parent[page_cid] = cid
                            page_index[page_cid] = int(page_no)
                            page_total[page_cid] = int(page_count)
                            page_to_rels[page_cid] = list(page_rels)
                        paged_parent_ids.append(cid)
                        page_children[cid] = list(page_ids)
                        page_total[cid] = int(page_count)
                        page_mode_reason[cid] = str(paged_reason or "oversized_low_yield_leaf")
                        page_browse_order[cid] = list(page_ids)
                    else:
                        leaf_category_ids.append(cid)
                desc: List[str] = []
                for child in child_specs:
                    child_cid = str(child.get("category_id") or "").strip()
                    if not child_cid:
                        continue
                    desc.append(child_cid)
                    desc.extend(list(category_children_recursive.get(child_cid) or []))
                category_children_recursive[cid] = desc
            return out

        groups = _walk(top_specs)
        if not groups:
            return None
        top_category_ids = [str(g.get("category_id") or "").strip() for g in groups if str(g.get("category_id") or "").strip()]
        visible_category_ids = list(top_category_ids)
        display_items = []
        for cid in visible_category_ids:
            rels = list(cat_to_rels.get(cid) or [])
            label = ""
            for g in groups:
                if str(g.get("category_id") or "") == cid:
                    label = str(g.get("label") or "").strip()
                    break
            display_items.append(f"{cid} {label}({len(rels)}) e.g. {_sample(rels)}".strip())

        all_rels: List[str] = []
        seen_rels: Set[str] = set()
        for rid in ids_order:
            rel = id_to_rel[rid]
            if rel not in seen_rels:
                seen_rels.add(rel)
                all_rels.append(rel)

        depth = max(category_depth.values()) if category_depth else 1
        recursive_parent_ids = [
            str(cid)
            for cid, kids in child_order.items()
            if str(cid).strip() and isinstance(kids, list) and bool(kids)
        ]
        leaf_budget = int(getattr(self, "relation_grouping_leaf_budget", 8))
        top_bucket_sizes = {str(cid): len(list(cat_to_rels.get(cid) or [])) for cid in top_category_ids}
        large_unsplit_top_category_ids = [
            str(cid)
            for cid in top_category_ids
            if len(list(cat_to_rels.get(cid) or [])) > leaf_budget
            and not list(child_order.get(cid) or [])
            and str(cid) not in {str(x) for x in paged_parent_ids if str(x).strip()}
        ]
        unresolved_relation_ids = self._normalize_grouping_ids(unresolved_relation_ids)
        unresolved_ratio = float(len(unresolved_relation_ids)) / float(max(1, len(ids_order)))
        supervision_quality = "acceptable_grouped"
        if unresolved_ratio > 0.25:
            supervision_quality = "wide_bucket_low_precision"
        elif recursive_parent_ids and unresolved_ratio <= 0.1 and not large_unsplit_top_category_ids:
            supervision_quality = "clean_recursive"
        out = {
            "depth": depth,
            "groups": groups,
            "display_items": display_items,
            "cat_to_rels": cat_to_rels,
            "category_depth": category_depth,
            "top_category_ids": top_category_ids,
            "visible_category_ids": visible_category_ids,
            "child_order": child_order,
            "all_relations": all_rels,
            "category_children_recursive": category_children_recursive,
            "category_parent": category_parent,
            "category_render_mode": category_render_mode,
            "category_labels": category_labels,
            "leaf_category_ids": leaf_category_ids,
            "expand_frontier": list(visible_category_ids),
            "paged_parent_ids": [str(cid) for cid in paged_parent_ids if str(cid).strip()],
            "page_children": {str(k): list(v) for k, v in page_children.items() if str(k).strip()},
            "page_parent": {str(k): str(v) for k, v in page_parent.items() if str(k).strip() and str(v).strip()},
            "page_index": {str(k): int(v) for k, v in page_index.items() if str(k).strip()},
            "page_total": {str(k): int(v) for k, v in page_total.items() if str(k).strip()},
            "page_to_rels": {str(k): list(v) for k, v in page_to_rels.items() if str(k).strip()},
            "page_mode_reason": {str(k): str(v) for k, v in page_mode_reason.items() if str(k).strip() and str(v).strip()},
            "page_browse_order": {str(k): list(v) for k, v in page_browse_order.items() if str(k).strip()},
            "page_parent_sizes": {str(k): int(v) for k, v in page_parent_sizes.items() if str(k).strip()},
            "page_ranked_rel_samples": {str(k): list(v) for k, v in page_ranked_rel_samples.items() if str(k).strip()},
        }
        if isinstance(diagnostics, dict):
            diagnostics.setdefault("leaf_budget", int(getattr(self, "relation_grouping_leaf_budget", 8)))
            diagnostics.setdefault("max_depth", int(getattr(self, "relation_grouping_max_depth", 4)))
            diagnostics.setdefault("recursive_parent_ids", recursive_parent_ids)
            diagnostics.setdefault("recursive_parent_count", len(recursive_parent_ids))
            diagnostics.setdefault("top_bucket_sizes_by_category_id", top_bucket_sizes)
            diagnostics.setdefault("large_unsplit_top_category_ids", large_unsplit_top_category_ids)
            diagnostics.setdefault("unresolved_relation_ids", list(unresolved_relation_ids))
            diagnostics.setdefault("unresolved_relation_count", len(unresolved_relation_ids))
            diagnostics.setdefault("unresolved_ratio", unresolved_ratio)
            diagnostics.setdefault("supervision_quality", supervision_quality)
            diagnostics.setdefault("paged_parent_ids", [str(cid) for cid in paged_parent_ids if str(cid).strip()])
            diagnostics.setdefault("paged_parent_count", len([cid for cid in paged_parent_ids if str(cid).strip()]))
            diagnostics.setdefault("page_size", int(getattr(self, "relation_grouping_leaf_budget", 8)))
            diagnostics.setdefault("page_parent_sizes_by_category_id", copy.deepcopy(page_parent_sizes))
            diagnostics.setdefault("page_ranked_rel_samples", copy.deepcopy(page_ranked_rel_samples))
            diagnostics.setdefault("page_mode_reason", copy.deepcopy(page_mode_reason))
            out["grouping_diagnostics"] = diagnostics
        return out

    def _attach_child_splits_to_specs(
        self,
        *,
        node_id: str,
        top_specs: Sequence[Dict[str, Any]],
        item_by_id: Dict[str, Dict[str, Any]],
        diagnostics: Optional[Dict[str, Any]],
        max_depth: int,
    ) -> List[Dict[str, Any]]:
        return [copy.deepcopy(spec) for spec in top_specs or [] if isinstance(spec, dict)]

    def _classify_relation_groups_incremental(
        self,
        *,
        node_id: str,
        entries: Sequence[Tuple[str, str]],
        depth: int,
    ) -> Optional[Dict[str, Any]]:
        return self._classify_relation_groups(node_id=node_id, entries=entries, depth=depth)

    def _classify_relation_groups_rules(
        self,
        *,
        node_id: str,
        id_to_rel: Dict[str, str],
        items: Sequence[Dict[str, Any]],
        item_by_id: Dict[str, Dict[str, Any]],
        depth: int,
        started_at: float,
    ) -> Optional[Dict[str, Any]]:
        max_depth = max(1, int(depth or getattr(self, "relation_grouping_max_depth", 4)))
        leaf_budget = max(1, int(getattr(self, "relation_grouping_leaf_budget", 8)))
        schema_hint = str(os.getenv("TOT_REL_GROUPING_SCHEMA", "") or "").strip().lower()
        rel_values = [str(rel or "").strip() for rel in (id_to_rel or {}).values()]
        use_wikidata_rules = (
            schema_hint in {"wikidata", "wd"}
            or (
                rel_values
                and sum(1 for rel in rel_values if WikidataRuleRelationGrouper.looks_wikidata_relation(rel))
                >= max(1, len(rel_values) // 2)
            )
        )
        use_kqapro_rules = (
            schema_hint in {"kqapro", "kqa"}
            or (
                rel_values
                and sum(1 for rel in rel_values if KQAProRuleRelationGrouper.looks_kqapro_relation(rel))
                >= max(1, len(rel_values) // 2)
            )
        )
        if use_kqapro_rules:
            grouper = KQAProRuleRelationGrouper(
                leaf_budget=leaf_budget,
                max_depth=max_depth,
            )
            top_specs, diagnostics = grouper.build_specs(items=items, id_to_rel=id_to_rel)
            protocol = str(diagnostics.get("protocol") or "kqapro_rule_schema_tree_v1")
        elif use_wikidata_rules:
            grouper = WikidataRuleRelationGrouper(
                leaf_budget=leaf_budget,
                max_depth=max_depth,
            )
            top_specs, diagnostics = grouper.build_specs(items=items, id_to_rel=id_to_rel)
            protocol = "wikidata_rule_property_catalog_v1"
        else:
            generic_prefixes = tuple(getattr(self, "_relation_group_generic_prefixes", ()) or ())
            metadata_prefixes = tuple(
                dict.fromkeys(
                    list(FreebaseRuleRelationGrouper.DEFAULT_METADATA_PREFIXES)
                    + [str(prefix).strip() for prefix in generic_prefixes if str(prefix).strip()]
                )
            )
            grouper = FreebaseRuleRelationGrouper(
                metadata_prefixes=metadata_prefixes,
                leaf_budget=leaf_budget,
                max_depth=max_depth,
            )
            top_specs, diagnostics = grouper.build_specs(items=items, id_to_rel=id_to_rel)
            protocol = "freebase_rule_trie_v1"
        if not top_specs:
            diagnostics["fallback_reason"] = "rule_grouping_no_specs"
            self._last_relation_grouping_debug = {
                "ok": False,
                "scope_id": str(node_id),
                "reason": diagnostics["fallback_reason"],
                "diagnostics": copy.deepcopy(diagnostics),
            }
            self._profile_emit(
                "grouping.classify_relation_groups",
                level="verbose",
                node_id=str(node_id),
                relation_count=len(id_to_rel),
                depth=int(depth or 0),
                backend="rules",
                ok=False,
                reason=diagnostics["fallback_reason"],
                duration_ms=(time.perf_counter() - started_at) * 1000.0,
            )
            return None
        grouped = self._build_grouped_metadata_from_specs(
            id_to_rel=id_to_rel,
            top_specs=top_specs,
            diagnostics=diagnostics,
            item_by_id=item_by_id,
        )
        if isinstance(grouped, dict):
            grouped_diag = grouped.setdefault("grouping_diagnostics", {})
            grouped_diag["protocol"] = protocol
            grouped_diag["backend"] = "rules"
            grouped_diag["bucket_sizes"] = {
                str(g.get("label") or f"group_{idx}"): len(g.get("members") or [])
                for idx, g in enumerate(grouped.get("groups") or [], 1)
                if isinstance(g, dict)
            }
            self._last_relation_grouping_debug = {
                "ok": True,
                "scope_id": str(node_id),
                "reason": "",
                "diagnostics": copy.deepcopy(grouped_diag),
            }
        else:
            diagnostics["fallback_reason"] = str(
                diagnostics.get("fallback_reason") or "rule_build_grouped_metadata_failed"
            )
            self._last_relation_grouping_debug = {
                "ok": False,
                "scope_id": str(node_id),
                "reason": diagnostics["fallback_reason"],
                "diagnostics": copy.deepcopy(diagnostics),
            }
        self._profile_emit(
            "grouping.classify_relation_groups",
            level="verbose",
            node_id=str(node_id),
            relation_count=len(id_to_rel),
            depth=int(depth or 0),
            backend="rules",
            ok=bool(isinstance(grouped, dict)),
            duration_ms=(time.perf_counter() - started_at) * 1000.0,
        )
        return grouped

    def _classify_relation_groups(
        self,
        *,
        node_id: str,
        entries: Sequence[Tuple[str, str]],
        depth: int,
    ) -> Optional[Dict[str, Any]]:
        t0 = time.perf_counter()
        rels = [str(rel) for rel, _ in entries if rel]
        if not rels:
            return None
        self._ensure_relation_grouping_resources()
        id_to_rel = {f"R{i:04d}": rel for i, rel in enumerate(rels, 1)}
        items = self._build_relation_grouping_items(id_to_rel=id_to_rel)
        item_by_id = {str(item.get("id")): item for item in items if isinstance(item, dict)}
        backend = self._normalize_relation_grouping_backend(getattr(self, "relation_grouping_backend", None))
        self.relation_grouping_backend = backend
        hybrid_rule_fallback_reason = ""
        if backend in {"rules", "hybrid"}:
            try:
                grouped = self._classify_relation_groups_rules(
                    node_id=node_id,
                    id_to_rel=id_to_rel,
                    items=items,
                    item_by_id=item_by_id,
                    depth=depth,
                    started_at=t0,
                )
            except Exception as exc:
                diagnostics_rule = {
                    "protocol": "freebase_rule_trie_v1",
                    "backend": "rules",
                    "fallback_reason": f"rule_exception:{exc}",
                }
                hybrid_rule_fallback_reason = diagnostics_rule["fallback_reason"]
                self._last_relation_grouping_debug = {
                    "ok": False,
                    "scope_id": str(node_id),
                    "reason": diagnostics_rule["fallback_reason"],
                    "diagnostics": diagnostics_rule,
                }
                grouped = None
            if isinstance(grouped, dict) or backend == "rules":
                return grouped
        diagnostics: Dict[str, Any] = {
            "protocol": "bucket_discovery_assignment_v1",
            "backend": "llm",
            "prefiltered_relation_ids": [],
            "prefiltered_relations": [],
            "top_level_repaired": False,
            "top_level_repair_count": 0,
            "child_repairs": {},
            "child_split_parent_labels": [],
            "run_logs": {},
            "failed_run_paths": [],
            "fallback_reason": "",
            "bucket_sizes": {},
            "incremental_chunk_size": int(getattr(self, "relation_grouping_chunk_size", 50)),
        }
        if hybrid_rule_fallback_reason:
            diagnostics["hybrid_rule_fallback_reason"] = hybrid_rule_fallback_reason
        max_depth = max(1, int(depth or 1))
        top_specs, top_meta = self._build_relation_group_spec_tree(
            node_id=str(node_id),
            items=items,
            item_by_id=item_by_id,
            depth_level=1,
            max_depth=max_depth,
            mode="top",
            diagnostics=diagnostics,
        )
        diagnostics["top_level_repaired"] = bool(top_meta.get("repaired"))
        diagnostics["top_level_repair_count"] = int(top_meta.get("repair_count") or 0)
        if not isinstance(top_specs, list):
            diagnostics["fallback_reason"] = (
                diagnostics.get("fallback_reason")
                or ";".join(str(err) for err in (top_meta.get("final_errors") or []) if str(err).strip())
                or "top_level_grouping_failed"
            )
            self._last_relation_grouping_debug = {
                "ok": False,
                "scope_id": str(node_id),
                "reason": diagnostics["fallback_reason"],
                "diagnostics": copy.deepcopy(diagnostics),
            }
            return None
        grouped = self._build_grouped_metadata_from_specs(
            id_to_rel=id_to_rel,
            top_specs=top_specs,
            diagnostics=diagnostics,
            item_by_id=item_by_id,
        )
        if isinstance(grouped, dict):
            grouped["grouping_diagnostics"]["bucket_sizes"] = {
                str(g.get("label") or f"group_{idx}"): len(g.get("members") or [])
                for idx, g in enumerate(grouped.get("groups") or [], 1)
                if isinstance(g, dict)
            }
            self._last_relation_grouping_debug = {
                "ok": True,
                "scope_id": str(node_id),
                "reason": "",
                "diagnostics": copy.deepcopy(grouped.get("grouping_diagnostics") or {}),
            }
        else:
            self._last_relation_grouping_debug = {
                "ok": False,
                "scope_id": str(node_id),
                "reason": str(diagnostics.get("fallback_reason") or "build_grouped_metadata_failed"),
                "diagnostics": copy.deepcopy(diagnostics),
            }
        self._profile_emit(
            "grouping.classify_relation_groups",
            level="verbose",
            node_id=str(node_id),
            relation_count=len(rels),
            depth=int(depth or 0),
            backend="llm",
            ok=bool(isinstance(grouped, dict)),
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return grouped

    def _classify_set_relations_once(
        self,
        *,
        step_idx: Optional[int],
        ordered_relations: Sequence[str],
        depth: int,
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        rels = [str(rel).strip() for rel in ordered_relations if str(rel).strip()]
        debug: Dict[str, Any] = {
            "scope_id": f"set@step:{step_idx if step_idx is not None else '?'}",
            "ordered_relation_count": len(rels),
            "requested_depth": int(depth or 1),
            "backend": self._normalize_relation_grouping_backend(getattr(self, "relation_grouping_backend", None)),
            "cache_hit": False,
            "ok": False,
            "reason": "",
            "grouping_diagnostics": {},
        }
        if not rels:
            debug["reason"] = "no_relations"
            return None, debug
        cache = getattr(self, "_relation_group_cache_set", None)
        if not isinstance(cache, dict):
            self._relation_group_cache_set = {}
            cache = self._relation_group_cache_set
        cache_key = self._relation_grouping_set_key(rels, depth)
        cached = cache.get(cache_key)
        if isinstance(cached, dict):
            debug["cache_hit"] = True
            debug["ok"] = True
            debug["grouping_diagnostics"] = copy.deepcopy(cached.get("grouping_diagnostics") or {})
            return copy.deepcopy(cached), debug
        scope_id = str(debug["scope_id"])
        entries = [(rel, rel) for rel in rels]
        try:
            if len(rels) > max(0, int(getattr(self, "relation_grouping_threshold", 20))):
                grouped = self._classify_relation_groups_incremental(node_id=scope_id, entries=entries, depth=depth)
                debug["mode"] = "incremental"
            else:
                grouped = self._classify_relation_groups(node_id=scope_id, entries=entries, depth=depth)
                debug["mode"] = "one_shot"
        except Exception as exc:
            debug["reason"] = f"invoke_exception:{exc}"
            return None, debug
        if isinstance(grouped, dict):
            cache[cache_key] = copy.deepcopy(grouped)
            debug["ok"] = True
            debug["grouping_diagnostics"] = copy.deepcopy(grouped.get("grouping_diagnostics") or {})
            return grouped, debug
        last_dbg = copy.deepcopy(getattr(self, "_last_relation_grouping_debug", {}) or {})
        debug["reason"] = str(last_dbg.get("reason") or "grouping_returned_none")
        if isinstance(last_dbg.get("diagnostics"), dict):
            debug["grouping_diagnostics"] = copy.deepcopy(last_dbg.get("diagnostics") or {})
        return None, debug

    def _project_grouped_to_node(
        self,
        grouped_union_meta: Dict[str, Any],
        node_rel_set: Set[str],
    ) -> Optional[Dict[str, Any]]:
        if not isinstance(grouped_union_meta, dict) or not node_rel_set:
            return None
        groups_src = grouped_union_meta.get("groups") if isinstance(grouped_union_meta.get("groups"), list) else []
        if not groups_src:
            return None

        groups: List[Dict[str, Any]] = []
        cat_to_rels: Dict[str, List[str]] = {}
        category_depth: Dict[str, int] = {}
        display_items: List[str] = []
        top_category_ids: List[str] = []
        visible_category_ids: List[str] = []
        child_order: Dict[str, List[str]] = {}
        all_relations: List[str] = []
        seen_all: Set[str] = set()
        category_children_recursive: Dict[str, List[str]] = {}
        category_parent: Dict[str, str] = {}
        category_render_mode: Dict[str, str] = {}
        category_labels: Dict[str, str] = {}
        leaf_category_ids: List[str] = []
        paged_parent_ids: List[str] = []
        page_children: Dict[str, List[str]] = {}
        page_parent: Dict[str, str] = {}
        page_index: Dict[str, int] = {}
        page_total: Dict[str, int] = {}
        page_to_rels: Dict[str, List[str]] = {}
        page_mode_reason: Dict[str, str] = {}
        page_browse_order: Dict[str, List[str]] = {}
        diagnostics = copy.deepcopy(grouped_union_meta.get("grouping_diagnostics")) if isinstance(grouped_union_meta.get("grouping_diagnostics"), dict) else None

        def _sample(rels: Sequence[str]) -> str:
            vals = [str(r) for r in rels if str(r).strip()]
            return ", ".join(vals[:2]) if vals else "-"

        def _project_node(src: Dict[str, Any], parent_id: str = "") -> Optional[Dict[str, Any]]:
            if not isinstance(src, dict):
                return None
            cid = str(src.get("category_id") or "").strip()
            if not cid:
                return None
            label = str(src.get("label") or "").strip() or cid
            children_src = src.get("children") if isinstance(src.get("children"), list) else []
            projected_children: List[Dict[str, Any]] = []
            desc: List[str] = []
            members: List[str] = []
            if children_src:
                for child in children_src:
                    child_proj = _project_node(child, parent_id=cid)
                    if not isinstance(child_proj, dict):
                        continue
                    projected_children.append(child_proj)
                    child_cid = str(child_proj.get("category_id") or "").strip()
                    if child_cid:
                        desc.append(child_cid)
                        desc.extend(list(category_children_recursive.get(child_cid) or []))
                    for rel in child_proj.get("members") or []:
                        rel_s = str(rel).strip()
                        if rel_s and rel_s not in members:
                            members.append(rel_s)
            else:
                src_members = [str(r) for r in (src.get("members") or []) if str(r).strip()]
                members = [rel for rel in src_members if rel in node_rel_set]
            if not members:
                return None
            child_ids = [str(child.get("category_id") or "").strip() for child in projected_children if str(child.get("category_id") or "").strip()]
            category_depth[cid] = int(src.get("depth") or grouped_union_meta.get("category_depth", {}).get(cid) or 1)
            category_parent[cid] = str(parent_id or "")
            child_order[cid] = child_ids
            category_render_mode[cid] = "relations" if not child_ids else "groups"
            category_labels[cid] = label
            category_children_recursive[cid] = desc
            cat_to_rels[cid] = list(members)
            if not child_ids:
                leaf_category_ids.append(cid)
            return {
                "category_id": cid,
                "label": label,
                "members": members,
                "children": projected_children,
                "depth": int(category_depth[cid]),
                "is_leaf": not bool(child_ids),
                "render_mode": category_render_mode[cid],
            }

        for g in groups_src:
            proj = _project_node(g)
            if not isinstance(proj, dict):
                continue
            groups.append(proj)
            cid = str(proj.get("category_id") or "").strip()
            if cid:
                top_category_ids.append(cid)
                visible_category_ids.append(cid)
                rels = list(proj.get("members") or [])
                display_items.append(f"{cid} {str(proj.get('label') or '').strip()}({len(rels)}) e.g. {_sample(rels)}".strip())
                for rel in rels:
                    rel_s = str(rel).strip()
                    if rel_s and rel_s not in seen_all:
                        seen_all.add(rel_s)
                        all_relations.append(rel_s)

        if not groups:
            return None
        union_page_children = grouped_union_meta.get("page_children") if isinstance(grouped_union_meta.get("page_children"), dict) else {}
        union_page_parent = grouped_union_meta.get("page_parent") if isinstance(grouped_union_meta.get("page_parent"), dict) else {}
        union_page_index = grouped_union_meta.get("page_index") if isinstance(grouped_union_meta.get("page_index"), dict) else {}
        union_page_total = grouped_union_meta.get("page_total") if isinstance(grouped_union_meta.get("page_total"), dict) else {}
        union_page_to_rels = grouped_union_meta.get("page_to_rels") if isinstance(grouped_union_meta.get("page_to_rels"), dict) else {}
        union_page_mode_reason = grouped_union_meta.get("page_mode_reason") if isinstance(grouped_union_meta.get("page_mode_reason"), dict) else {}
        union_paged_parent_ids = {
            str(cid).strip()
            for cid in (grouped_union_meta.get("paged_parent_ids") or [])
            if str(cid).strip()
        }
        for parent_cid in [cid for cid in top_category_ids + list(category_parent.keys()) if str(cid).strip()]:
            parent_cid = str(parent_cid).strip()
            if parent_cid not in union_paged_parent_ids:
                continue
            if parent_cid not in cat_to_rels:
                continue
            candidate_pages = [str(cid).strip() for cid in (union_page_children.get(parent_cid) or []) if str(cid).strip()]
            kept_pages: List[str] = []
            for page_cid in candidate_pages:
                page_rels = [
                    str(rel).strip()
                    for rel in (union_page_to_rels.get(page_cid) or [])
                    if str(rel).strip() in node_rel_set
                ]
                if not page_rels:
                    continue
                kept_pages.append(page_cid)
                page_parent[page_cid] = parent_cid
                page_index[page_cid] = int(union_page_index.get(page_cid) or len(kept_pages))
                page_total[page_cid] = 0
                page_to_rels[page_cid] = list(page_rels)
                cat_to_rels[page_cid] = list(page_rels)
                category_depth[page_cid] = int((category_depth.get(parent_cid) or 1) + 1)
                category_parent[page_cid] = parent_cid
                child_order[page_cid] = []
                category_render_mode[page_cid] = "relations"
                category_labels[page_cid] = str(grouped_union_meta.get("category_labels", {}).get(page_cid) or f"Page {len(kept_pages)}").strip()
            if kept_pages:
                paged_parent_ids.append(parent_cid)
                page_children[parent_cid] = list(kept_pages)
                page_total[parent_cid] = len(kept_pages)
                page_mode_reason[parent_cid] = str(union_page_mode_reason.get(parent_cid) or "").strip()
                page_browse_order[parent_cid] = list(kept_pages)
                for idx, page_cid in enumerate(kept_pages, 1):
                    page_index[page_cid] = idx
                    page_total[page_cid] = len(kept_pages)
                    if page_cid not in leaf_category_ids:
                        leaf_category_ids.append(page_cid)
                category_render_mode[parent_cid] = "pages"
        out = {
            "depth": max(category_depth.values()) if category_depth else 1,
            "groups": groups,
            "display_items": display_items,
            "cat_to_rels": cat_to_rels,
            "category_depth": category_depth,
            "top_category_ids": top_category_ids,
            "visible_category_ids": visible_category_ids,
            "child_order": child_order,
            "all_relations": all_relations,
            "category_children_recursive": category_children_recursive,
            "category_parent": category_parent,
            "category_render_mode": category_render_mode,
            "category_labels": category_labels,
            "leaf_category_ids": leaf_category_ids,
            "expand_frontier": list(visible_category_ids),
            "paged_parent_ids": [str(cid) for cid in paged_parent_ids if str(cid).strip()],
            "page_children": {str(k): list(v) for k, v in page_children.items() if str(k).strip()},
            "page_parent": {str(k): str(v) for k, v in page_parent.items() if str(k).strip() and str(v).strip()},
            "page_index": {str(k): int(v) for k, v in page_index.items() if str(k).strip()},
            "page_total": {str(k): int(v) for k, v in page_total.items() if str(k).strip()},
            "page_to_rels": {str(k): list(v) for k, v in page_to_rels.items() if str(k).strip()},
            "page_mode_reason": {str(k): str(v) for k, v in page_mode_reason.items() if str(k).strip() and str(v).strip()},
            "page_browse_order": {str(k): list(v) for k, v in page_browse_order.items() if str(k).strip()},
        }
        if isinstance(diagnostics, dict):
            diagnostics["paged_parent_ids"] = [str(cid) for cid in paged_parent_ids if str(cid).strip()]
            diagnostics["paged_parent_count"] = len([cid for cid in paged_parent_ids if str(cid).strip()])
            out["grouping_diagnostics"] = diagnostics
        return out
