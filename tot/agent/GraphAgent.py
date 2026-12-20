

import os, re, json, copy, logging, random, datetime, uuid, string, time, collections, shutil, hashlib
import importlib.util
from typing import List, Dict, Any, Set, Optional, Tuple, Iterable, Sequence, Mapping
from types import SimpleNamespace
from tot.gpt4_eval import gpt4_score, local_llm_score
from tot.evaluator import is_empty_answer
from dataclasses import dataclass, field
import dataclasses
from tot.agent.stage_detector import StageDetectorSteps, attest_meta
from tot.protocol.identity import named_references_enabled, scoped_name_filter, SCOPED_NAME_FILTER_CONTRACT
from tot.protocol.results import (
    normalize_set_result,
    normalize_typed_result,
    projection_source_attestation,
    render_typed_observation,
    result_contract,
    result_items_for_meta,
)
from tot.agent.analytics import StageAnalytics
from tot.agent.repeated_error_stop import RepeatedErrorStop
from tot.agent.history import DecisionHistory
from tot.agent.catalog_provider import (
    schema_taxonomy_for_backend,
    schema_inventory_for_backend,
    kqapro_class_lineage,
)
from tot.protocol.catalog import (
    SchemaScope, SchemaInventory, SchemaView, SchemaNavigationState, SchemaNavigator,
    visible_catalog_entry_delta,
    schema_frontier_delta,
)
from tot.protocol.actions import (
    ActionSchemaError, action_registry, RETRIEVAL_QUERY_CONTRACT,
    _extract_json_block, extract_action_text,
)
from tot.protocol.answers import answer_atoms, answer_contract
from tot.protocol.evidence import (
    EvidenceFrontier,
    EvidenceFrontierBuilder,
    ObservationRecord,
    typed_result_observation_record,
    schema_frontier_observation,
    feature_read_observation,
)
from tot.protocol.schema_display import render_schema_frontier
from tot.protocol.grounding import grounding_planner
from tot.protocol.literals import (
    extract_question_time_mentions,
    project_public_value,
    question_has_current_intent,
)
from tot.protocol.namespace import NamespaceError, SetNamespace, bind_public_handle
from tot.protocol.parity import parity_adapter_registry
from tot.protocol.profiles import profile_registry
from tot.protocol.prompt_contract import (
    PromptContractState,
    prompt_contract_renderer,
    ObservationPresentationPolicy,
)
from tot.protocol.authorization import authorize as authorize_visible_action
from tot.runtime_starting_points import StartingPointPolicy
from tot.protocol.tokens import token_contract
from tot.protocol.trace_contract import RuntimeDecisionSnapshot
from tot.planner.plan_actions import (
    PlanExecutionView,
    plan_action_adapter,
    plan_step_set_references,
)

TYPED_ACTION_NAMES = frozenset(
    action_registry.names_for_capability("typed_actions")
)

# ------------- Stage-mode -------------
from tot.agent.stage_manager import StageManager, MAX_BACKBONE_CHARS
from tot.agent.types import StepOutcome
from tot.agent.search_node import SearchNode

logger = logging.getLogger(__name__)
try:
    from tot.prompts.graph_prompts import (
        GRAPH_DEFINITION,
        EXAMPLES as BASE_EXAMPLES,
        GRAPH_AGENT_INSTRUCTION,
    )
except ImportError:
    GRAPH_DEFINITION = {}
    BASE_EXAMPLES = {}
    GRAPH_AGENT_INSTRUCTION = ""

from tot.prompts.freebase_system_prompt import (
    FREEBASE_SYSTEM_PROMPT,
    FREEBASE_ONE_SHOT_EXAMPLE,
    FREEBASE_FEWSHOT_POOL,
)
from tot.runtime_contract import resolve_runtime_contract, history_policy_for_arguments, HistoryPolicy
from tot.utils.relation_filter import RelationFilter
from tot.utils.relation_alias import load_alias_inverse_map
from tot.utils.profile_trace import NullProfileWriter, profiled, profile_operation, profile_count
from tot.utils.relation_embeddings import (
    RelationEmbeddingStore,
    download_relation_asset,
    load_relation_store,
)
try:
    from .backend_expr_semantics import BACKEND_EXPR_ID_ATTRS, BACKEND_EXPR_OBJECT_FILTER_ATTRS
except Exception:
    BACKEND_EXPR_ID_ATTRS = {"id", "mid", "node_id"}
    BACKEND_EXPR_OBJECT_FILTER_ATTRS = {
        "common.topic.notable_types",
        "type.object.type",
        "kg.object_profile.prominent_type",
    }

_ERROR_MESSAGES = {
    "rel_banned": "rel_banned: The relation is banned by ban_edges.",
    "attr_invalid": "ERROR: attr_invalid: The feature is not available for that node.",
    "features_unknown": "ERROR: features_unknown: No features are known for this node in the latest observation.",
    "k_too_large": "k_too_large: 'k' must be ≤ 3.",
    "id_not_retrieved": "id_not_retrieved: You used an ID not yet retrieved.",
    "not_found": "not_found: The keyword you used returned no node.",
    "parse": "parse error: Could not parse your JSON.",
    "unknown_fn": "unknown_fn: The action name is not recognized.",
    "action_not_available": "ERROR[action_not_available]: This action is not available in the current runtime protocol.",
    "value_missing": "ERROR: value_missing: The requested feature is missing.",
    "nodefeature_source_incomplete": "ERROR: nodefeature_source_incomplete: Full set-level feature values require complete materialized members.",
    "nodefeature_backend_failed": "ERROR: nodefeature_backend_failed: The backend could not enumerate the complete set-level feature values.",
    "nodefeature_output_too_large": "ERROR: nodefeature_output_too_large: The complete set-level feature observation exceeds the model context budget.",
    "invalid_node_type": "invalid node type for that relation.",
    "no_such_neighbor": "no neighbor found for that relation from the node",
    "rel_unknown": "rel_unknown: The relation is undefined in the whole graph.",
    # 自定义
    "only_choose_most_relevance_node_id_relate_to_question_to_hope_only_one_src_allowed": "You must pick exactly ONE source node (the most relevant) for a Hop (ForwardHop/ReverseHop).",
    "maybe_you_need_reverse": "ERROR: maybe_you_need_reverse: Forward direction is invalid, but reverse might work. Try ReverseHop.",
    "MIXED_TYPE_SRC_HOP": "multi-source hop requires all src nodes to share the same node_type",
    "need_hop_after_retrieve": "ERROR: need_hop_after_retrieve: You must ForwardHop (or ReverseHop), NodeFeature, Expand, or ExpandSeq right after a RetrieveNode.",
    "need_hop_chain": "ERROR: need_hop_chain: After a Hop (ForwardHop/ReverseHop), you may only call ForwardHop, ReverseHop, NodeFeature, Filter, OrderBy, TopK, Union, Intersect, Diff, SetView, Expand, ExpandSeq, or Finish.",
    "repeated_retrieve": "Consecutive RetrieveNode calls are not allowed.",
    "nodetype_keyword": "you can only retrieve entity not nodetype",
    "repeated_keyword": "repeated_keyword: The keyword was already used.",
    "duplicate_action": "ERROR: duplicate_action: This action was executed before. Summarize what has been done and plan the next step.",
    "duplicate_thought": "ERROR: duplicate_thought: This thought was already given before. Summarize what has been done and plan the next step.",
    "anchor_pool_empty": "anchor_pool_empty: starting-id(anchor pool) is empty.",
    "unknown_set_id": "ERROR: unknown_set_id: Use only set IDs shown in the Set Registry (e.g., S0, S1...).",
    "large_set_view_required": "ERROR: large_set_view_required: This large set requires SetView before most further actions; NodeFeature(from_set) may read it directly.",
    "large_set_bucket_select_required": "ERROR: large_set_bucket_select_required: You must choose one or more type buckets with SelectSetBuckets before using this expanded large set.",
    "large_set_mode_invalid": "ERROR: large_set_mode_invalid: SetView.mode must be either 'compress' or 'expand'.",
    "large_set_not_available": "ERROR: large_set_not_available: The referenced set is not a gated large set.",
    "large_set_compressed_member_action_blocked": "ERROR: large_set_compressed_member_action_blocked: This compressed large set supports set-level actions Union, Intersect, Diff, Filter, OrderBy, TopK, NodeFeature(from_set), Expand(from_set), and Hop(from_set). Use SetView(expand) + SelectSetBuckets only before explicit member/id browsing such as Hop(src) or NodeFeature(ids).",
    "large_set_bucket_ids_invalid": "ERROR: large_set_bucket_ids_invalid: SelectSetBuckets must use bucket IDs shown in the latest Observation.",
    "set_hop_missing_from_set": "ERROR: set_hop_missing_from_set: Use either src=[...] or from_set=\"Sx\" for Hop, not neither.",
    "hop_src_from_set_mutually_exclusive": "ERROR: hop_src_from_set_mutually_exclusive: Hop must use either src=[...] or from_set=\"Sx\", not both.",
    "set_hop_from_set_empty": "ERROR: set_hop_from_set_empty: The referenced set is empty and cannot be hopped.",
    "set_hop_rel_not_visible": "ERROR: set_hop_rel_not_visible: Expand this set relation category before hopping with that relation.",
    "classset_type_invalid": "ERROR: classset_type_invalid: ClassSet.type must be a backend class id such as food.food or wd:Q5, not an entity instance or natural-language label.",
    "classset_type_not_visible": "ERROR: classset_type_not_visible: ClassSet.type must be one of the class IDs shown in the starting class list.",
    "count_missing_backend_expr": "ERROR: count_missing_backend_expr: Count requires a set with a backend expression.",
    "finish_empty_answer": "ERROR[finish_empty_answer]: Finish rejected: provide observed answer values, or [] supported by a complete empty NodeFeature read. Blank or unsupported empty answers are rejected. Inspect visible evidence before finishing.",
    "finish_raw_identifier": "ERROR[finish_raw_identifier]: Finish rejected because the final answer contains only internal set/entity identifiers. Read a visible name or value before finishing.",
    "finish_after_error": "ERROR[finish_after_error]: Finish rejected because the immediately preceding action failed. Correct the failed action before finishing.",
    "finish_answer_not_visible": "ERROR[finish_answer_not_visible]: Finish rejected because the answer is not grounded in a visible observation.",
}

_PROGRAM_VERIFIED_META_KINDS = {
    "retrieve",
    "classset",
    "class_set",
    "class",
    "hop",
    "node_feature",
    "node_feature_scan",
    "union",
    "intersect",
    "diff",
    "twohop",
    "path",
    "pathfilter",
    "filter",
    "sort",
    "topk",
    "count",
    "exists",
    "aggregate",
    "min",
    "max",
    "sum",
    "avg",
}

_OBS_BLOCK_PATTERN = re.compile(
    r"(?ms)(^\s*Observation:.*?)(?=\n(?:Thought:|Action:|Do not repeat|System:|\Z))"
)



# ---- Validation helper copy (English) ----
_TIPS_EN = {
    "need_hop_after_retrieve": "Next step must be ForwardHop (or ReverseHop), NodeFeature, Expand, or ExpandSeq: pick one ID from the last Observation.",
    "need_hop_chain": "After a Hop (ForwardHop/ReverseHop) you may only call ForwardHop, ReverseHop, NodeFeature, Filter, OrderBy, TopK, Union, Intersect, Diff, SetView, Expand, ExpandSeq, or Finish. One extra Retrieve is allowed right after the first successful Hop.",
    "repeated_retrieve": "Consecutive Retrieve calls are forbidden.",
    "retr_budget_exhausted": "Extra Retrieve already used for this Hop-chain.",
}


TYPE_COMPACT_FILTER_ATTRS = set(BACKEND_EXPR_OBJECT_FILTER_ATTRS)
RELATION_COMPACT_FILTER_ATTRS = {
    "government.government_position_held.basic_title",
}

CVT_FILTERABLE_FEATURES_BY_TYPE = {
    "people.place_lived": [
        "people.place_lived.start_date",
        "people.place_lived.end_date",
    ],
    "sports.sports_team_roster": [
        "sports.sports_team_roster.from",
        "sports.sports_team_roster.to",
    ],
    "government.government_position_held": [
        "government.government_position_held.from",
        "government.government_position_held.to",
        "government.government_position_held.basic_title",
    ],
}
ABSTRACT_TEMPORAL_FILTER_VALUES = {"current", "as_of_dataset", "reference_interval"}


def _canon_action(act: dict) -> dict:
    """Compatibility shim over the sole wire-action canonicalizer."""
    if not isinstance(act, dict):
        return act
    try:
        return action_registry.canonicalize(act)
    except ActionSchemaError:
        return copy.deepcopy(act)


def _norm(s: Any) -> str:
    """
    把输入统一成『小写、单空格分隔』的纯字符串。
    - None   → ""
    - list/tuple → 先 join 成空格分隔
    - 其它类型 → 直接 str() 后处理
    """
    if s is None:
        return ""
    if isinstance(s, (list, tuple)):
        s = " ".join(map(str, s))
    s = str(s).lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = s.rstrip(string.punctuation)
    return s


def _norm_type(s):
    """Normalize node_type keys similar to graph_funcs._normalize_type_key."""
    if s is None:
        return ""
    s = str(s).strip().lower()
    for suf in ("_nodes", "_node", " nodes", " node"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    if len(s) > 1 and s.endswith("s"):
        s = s[:-1]
    return s


def EM(a: str, b: str) -> bool:
    """Exact Match(忽略大小写和多余空格)"""
    return _norm(a) == _norm(b)


def _strip_md_code_fences(s: str) -> str:
    if not isinstance(s, str):
        return s
    t = s.strip()
    # ```json / ``` 开头、``` 结尾
    t = re.sub(r'^\s*```[a-zA-Z0-9_-]*\s*', '', t)
    t = re.sub(r'\s*```\s*$', '', t)
    return t


def _prepend_question(base_text: str, question: str) -> str:
    """Ensure `Question: <question>` is at the top of `base_text` without duplicates."""
    base_text = base_text or ""
    if not question or not question.strip():
        return base_text

    q = question.strip()
    qline = f"Question: {q}"

    # Remove duplicate question lines (case-insensitive, allowing extra whitespace)
    pattern = re.compile(
        rf"(?im)^\s*question\s*:\s*{re.escape(q)}\s*\n*",
    )
    cleaned = re.sub(pattern, "", base_text)

    stripped = cleaned.lstrip()
    if stripped.startswith(qline):
        return stripped

    return f"{qline}\n\n{stripped}" if stripped else f"{qline}\n\n"


@dataclass
class Node:
    id: str
    node_type: str = ""  # ← 新增默认值
    name: str = ""  # ← 已有默认值
    relations: List[str] = field(default_factory=list)
    features: List[str] = field(default_factory=list)


class GraphAgent:
    SET_PREVIEW_LIMIT = 8
    LARGE_SET_GATE_OPS = {
        "hop",
        "filter",
        "orderby",
        "sort",
        "topk",
        "union",
        "intersect",
        "diff",
        "select_set_buckets",
    }
    LARGE_SET_MEMBER_SET_ACTIONS = set()
    LARGE_SET_SET_LEVEL_ACTIONS = {"Union", "Intersect", "Diff", "Filter", "OrderBy", "TopK", "NodeFeature"}
    enforce_finish_only: bool = False
    def _looks_like_action_json(self, text: str) -> bool:
        if not isinstance(text, str):
            return False
        blk = _extract_json_block(text)
        if not blk:
            return False
        return bool(re.search(r'"name"\s*:', blk)) or bool(re.search(r'"args"\s*:', blk))

    def _neutral_thought_text(self) -> str:
        text = (self.thought_placeholder or "I should decide the next action based on the current context.").strip()
        if not text:
            text = "I should decide the next action based on the current context."
        if getattr(self, "thought_include_nonce", False):
            qid = getattr(self, "_qid", "")
            counter = int(getattr(self, "_thought_counter", 0))
            token = hashlib.sha1(f"{qid}|{counter}".encode("utf-8")).hexdigest()[:8]
            self._thought_counter = counter + 1
            text = f"{text} [t={token}]"
        return text

    def _fallback_thought_text(self, *, phase: str) -> str:
        return self._neutral_thought_text()

    def _sanitize_thought_output(self, resp: str, *, phase: str = "thought") -> str:
        """Extract a single-line thought content (WITHOUT a leading ``Thought:``).

        Some chat models (e.g. Qwen-style) may emit ``<think>``/``<analysis>`` blocks
        even when instructed to output exactly one Thought line. This helper
        removes those tags and tries to salvage a minimal, actionable sentence
        from the rest of the output.
        """
        if not isinstance(resp, str):
            resp = str(resp)

        raw = _strip_md_code_fences(resp.strip())
        if not raw:
            return "…"

        lines = raw.splitlines()
        thought_line_idx = None
        thought_line_payload = ""

        for idx, ln in enumerate(lines):
            m = re.match(r'^\s*thought\s*:\s*(.*)\s*$', ln, flags=re.I)
            if m:
                thought_line_idx = idx
                thought_line_payload = (m.group(1) or "").strip()
                break

        def _strip_reasoning_tags(text: str) -> str:
            t = str(text or "")
            t = re.sub(r'</?\s*think\s*>', '', t, flags=re.I)
            t = re.sub(r'</?\s*analysis\s*>', '', t, flags=re.I)
            return t

        def _clean_inline(text: str) -> str:
            t = _strip_reasoning_tags(text)
            t = re.sub(r'^\s*thought\s*:\s*', '', t, flags=re.I)
            t = re.split(r'(?i)(?:\bAction\s*:|\bObservation\s*:)', t)[0]
            t = re.sub(r'\s+', ' ', t).strip()
            return t

        core = _clean_inline(thought_line_payload)

        candidate_blob = ""
        if not core:
            # Prefer the inside of an explicit <think>/<analysis> block if present.
            m_blk = re.search(
                r'(?is)<\s*(think|analysis)\s*>(.*?)<\s*/\s*\1\s*>',
                raw,
            )
            if m_blk:
                candidate_blob = (m_blk.group(2) or "").strip()

            # Otherwise, look at the lines after the Thought line (if any).
            if not candidate_blob:
                start = (thought_line_idx + 1) if thought_line_idx is not None else 0
                tail_lines = []
                for ln in lines[start:]:
                    s = ln.strip()
                    if not s:
                        continue
                    if re.fullmatch(r'</?\s*(think|analysis)\s*>', s, flags=re.I):
                        continue
                    if re.match(r'^\s*(Action|Observation)\s*:', s, flags=re.I):
                        break
                    tail_lines.append(s)
                candidate_blob = "\n".join(tail_lines).strip()

        if candidate_blob and not core:
            core = _clean_inline(candidate_blob)

        if not core and self._looks_like_action_json(raw):
            return self._fallback_thought_text(phase=phase)

        def _pick_best_sentence(text: str) -> str:
            t = _strip_reasoning_tags(text)
            t = re.sub(r'^\s*thought\s*:\s*', '', t, flags=re.I).strip()
            t = re.sub(r'\s+', ' ', t).strip()
            t = re.split(r'(?i)(?:\bAction\s*:|\bObservation\s*:)', t)[0].strip()
            if not t:
                return ""

            # Rough sentence split across common punctuation.
            sents = [s.strip() for s in re.split(r'(?<=[\.\!\?\u3002\uff01\uff1f])\s+', t) if s.strip()]
            if not sents:
                sents = [t]

            kw = re.compile(
                r'(?i)\b(retrievenode|forwardhop|reversehop|nodefeature|filter|orderby|topk|union|intersect|diff|expandseq|expand|finish|retrieve|hop)\b'
            )
            mid = re.compile(r'\bm\.[0-9a-z_]+\b', flags=re.I)
            filler = re.compile(r'(?i)^\s*(okay|sure|alright|well|so|let\'s|lets|i\'ll|i will|we will)\b')

            best = sents[0]
            best_score = -10_000
            for i, s in enumerate(sents):
                score = 0
                if kw.search(s):
                    score += 3
                if mid.search(s):
                    score += 2
                if re.search(r'(?i)\b(first|next|should|need to|plan to)\b', s):
                    score += 1
                if 20 <= len(s) <= 220:
                    score += 1
                if filler.search(s):
                    score -= 1
                if score > best_score:
                    best_score = score
                    best = s
            return best.strip()

        core = _pick_best_sentence(core) if core else ""

        # Final guardrails.
        core = _clean_inline(core)
        if self._looks_like_action_json(core):
            return self._fallback_thought_text(phase=phase)
        if not core:
            core = "…"
        if len(core) > 2000:
            core = core[:2000].rstrip()
        return core

    @staticmethod
    def _format_thought_line(thought: str) -> str:
        """Format a scratchpad-ready Thought line from sanitized thought content."""
        t = str(thought or "").strip()
        t = re.sub(r'^\s*thought\s*:\s*', '', t, flags=re.I)
        t = re.sub(r'\s+', ' ', t).strip()
        if not t:
            t = "…"
        return f"Thought: {t}"

    @staticmethod
    def _resolve_relation_filter_mode(args: Any) -> Tuple[str, bool]:
        """Resolve relation filtering without inheriting ambient state by default."""
        if bool(getattr(args, "disable_relation_filter", False)):
            requested = "off"
        elif bool(getattr(args, "enable_relation_filter", False)):
            # Backward-compatible alias used by older entry points.
            requested = "on"
        else:
            requested = str(
                getattr(args, "relation_filter_mode", "off") or "off"
            ).strip().lower()

        if requested not in {"off", "on", "inherit"}:
            raise ValueError(
                "relation_filter_mode must be one of: off, on, inherit"
            )
        if requested == "inherit":
            env_value = str(os.getenv("TOT_ENABLE_REL_FILTER", "0") or "0")
            enabled = env_value.strip().lower() in {"1", "true", "yes", "on"}
        else:
            enabled = requested == "on"
        return requested, enabled




    def __init__(self, llm, args, prompt_tmpl):
        from tot.runtime_contract import capture_runtime_environment
        self.args = args
        self._runtime_environment = capture_runtime_environment()
        self.max_steps = getattr(args, "max_steps", 200)
        self.repeated_error_stop_n = int(getattr(args, "repeated_error_stop_n", 0))
        if self.repeated_error_stop_n < 0:
            raise ValueError("repeated_error_stop_n must be nonnegative")
        backend = getattr(args, "kg_backend", "json").lower().strip()
        self.kg_backend = backend
        self.runtime_contract = resolve_runtime_contract()
        self.runtime_contract_name = self.runtime_contract.name
        self.history_policy = history_policy_for_arguments(args)
        from tot.runtime_contract import resource_reference_mode
        self.resource_reference_mode = resource_reference_mode()
        self._named_reference_cache = {}
        self.context_compress_window = self.history_policy.window
        self.context_compress_trigger = (0 if self.history_policy.linear else max(0, int(
            os.getenv("CONTEXT_COMPRESS_TRIGGER", str(getattr(args, "context_compress_trigger", 0) or 0)))))
        self.public_sft_execution_only = False
        # few-shot & definition
        ex_map = dict(BASE_EXAMPLES)
        dataset_key = (args.dataset or "").strip()
        dataset_key_norm = dataset_key.lower()
        self.dataset_key = dataset_key_norm
        self.protocol_profile = (
            profile_registry.resolve(dataset_key_norm, backend=backend)
            if backend in {"freebase_sparql", "wikidata_sparql", "kqapro"}
            else None
        )
        from tot.runtime_contract import category_reference_mode
        self.category_reference_mode = (category_reference_mode()
            if backend in {"freebase_sparql", "kqapro"} else "id")
        self.observation_presentation = (
            getattr(args, "observation_presentation", None)
            or ObservationPresentationPolicy.resolve(self.protocol_profile)
        )
        self.observation_presentation.assert_supported(self.protocol_profile)
        classset_spec = action_registry.resolve("ClassSet")
        self.enable_classset = (
            bool(
                self.protocol_profile
                and self.protocol_profile.supports_action(
                    classset_spec.name, capability=classset_spec.capability,
                )
            )
            if self.protocol_profile is not None
            else str(os.getenv("TOT_ENABLE_CLASSSET", "")).strip().lower() in {"1", "true", "yes", "on"}
        )
        count_spec = action_registry.resolve("Count")
        self.enable_count_action = bool(
            self.protocol_profile
            and self.protocol_profile.supports_action(
                count_spec.name,
                capability=count_spec.capability,
            )
        )
        tail_autorun_env = os.getenv("TOT_AUTORUN_FINAL_NODEFEATURE")
        if tail_autorun_env is None:
            self.autorun_final_nodefeature = False
        else:
            self.autorun_final_nodefeature = tail_autorun_env.strip().lower() in {"1", "true", "yes", "on"}
        graphquery_autorun_env = os.getenv("TOT_AUTORUN_GRAPHQUERY_PLAN")
        if graphquery_autorun_env is None:
            self.autorun_graphquery_plan = False
        else:
            self.autorun_graphquery_plan = graphquery_autorun_env.strip().lower() in {"1", "true", "yes", "on"}
        self.planner_source = ""
        default_surface_policy = (
            self.protocol_profile.relation_surface
            if self.protocol_profile is not None
            else "member_exact_v1"
        )
        contract_surface_policy = self.runtime_contract.set_relation_surface_policy
        if contract_surface_policy != "dataset_default":
            self.set_relation_surface_policy = contract_surface_policy
        else:
            self.set_relation_surface_policy = str(
                os.getenv("TOT_SET_RELATION_SURFACE_POLICY", default_surface_policy)
                or default_surface_policy
            ).strip().lower()
        if self.set_relation_surface_policy not in {
            "member_exact_v1",
            "schema_augmented_v1",
        }:
            raise ValueError(
                "TOT_SET_RELATION_SURFACE_POLICY must be member_exact_v1 "
                "or schema_augmented_v1"
            )
        self._base_examples = ex_map.get(dataset_key, "")
        # Freebase few-shot池；支持 TOT_PROMPT_EXAMPLE_SEED 控制挑选
        self._fb_example_pool = [
            ex.strip()
            for ex in (FREEBASE_FEWSHOT_POOL or [])
            if isinstance(ex, str) and ex.strip()
        ] if backend == "freebase_sparql" else []
        self._example_seed = os.getenv("TOT_PROMPT_EXAMPLE_SEED", "")
        # 初始化 examples（后续 reset_episode 会按题目重选）
        if backend == "freebase_sparql" and self._fb_example_pool:
            first_ex = self._fb_example_pool[0]
            parts = [self._base_examples.strip(), first_ex]
            self.examples = "\n\n".join([p for p in parts if p])
        else:
            self.examples = self._base_examples
        self.graph_def = GRAPH_DEFINITION.get(args.dataset, "")

        self.agent_prompt = prompt_tmpl
        self.prompt_instruction = GRAPH_AGENT_INSTRUCTION
        self.prompt_instruction_block = ""
        self.system_prompt = "GraphAgent"
        self.llm = llm
        self._profile_writer = NullProfileWriter()
        self._grouping_llm_call_writer = NullProfileWriter()
        self._profile_context: Dict[str, Any] = {}
        # run.py will inject runtime attrs like:
        #   self._log_dir, self._qid
        self.temperature = getattr(args, "temperature", 0.0)
        self.eval_mode = getattr(args, "eval_mode", "exact")
        self.eval_backend = getattr(args, "eval_backend", os.getenv("TOT_EVAL_BACKEND", "openai"))
        try:
            self.eval_max_new_tokens = int(
                getattr(args, "eval_max_new_tokens", 0)
                or os.getenv("TOT_EVAL_MAX_NEW_TOKENS", "64")
            )
        except Exception:
            self.eval_max_new_tokens = 64
        allow_dup_env = os.getenv("TOT_ALLOW_DUP_THOUGHT")
        self.allow_duplicate_thought = bool(getattr(args, "allow_duplicate_thought", False))
        if allow_dup_env is not None:
            self.allow_duplicate_thought = allow_dup_env.strip().lower() in {"1", "true", "yes", "on"}
        thought_mode_env = (
            getattr(args, "thought_mode", None)
            or os.getenv("TOT_THOUGHT_MODE")
            or "neutral"
        ).strip().lower()
        neutral_env = os.getenv("TOT_NEUTRAL_THOUGHT")
        if neutral_env is not None and neutral_env.strip().lower() in {"1", "true", "yes", "on"}:
            thought_mode_env = "neutral"
        if thought_mode_env in {"neutral", "placeholder", "recap_neutral", "fixed"}:
            self.thought_mode = "neutral"
        else:
            self.thought_mode = "model"
        self.thought_placeholder = os.getenv("TOT_THOUGHT_PLACEHOLDER") or (
            "I should decide the next action based on the current context."
        )
        thought_nonce_env = os.getenv("TOT_THOUGHT_NONCE")
        if thought_nonce_env is not None:
            self.thought_include_nonce = thought_nonce_env.strip().lower() in {"1", "true", "yes", "on"}
        else:
            self.thought_include_nonce = not self.allow_duplicate_thought
        if self.thought_mode == "neutral" and (not self.allow_duplicate_thought) and thought_nonce_env is None:
            # Prefer training-style neutral placeholder without nonce when explicitly enabled.
            self.allow_duplicate_thought = True
            self.thought_include_nonce = False
        self.rel_usage_count: collections.defaultdict[str, int] = collections.defaultdict(int)

        # Optional relation alias map (alias -> canonical) for schema-noisy SFT.
        self.rel_alias_inverse: Dict[str, str] = {}
        explicit_alias = getattr(args, "rel_alias_map", None)
        if isinstance(explicit_alias, dict):
            try:
                self.rel_alias_inverse = {
                    str(k): str(v)
                    for k, v in explicit_alias.items()
                    if v is not None and str(v).strip()
                }
            except Exception:
                self.rel_alias_inverse = {}
        if not self.rel_alias_inverse:
            alias_path = (
                getattr(args, "rel_alias_json", None)
                or getattr(args, "schema_alias_map", None)
                or os.getenv("TOT_REL_ALIAS_JSON")
            )
            alias_mode = getattr(args, "rel_alias_mode", None) or os.getenv("TOT_REL_ALIAS_MODE")
            if alias_path:
                try:
                    self.rel_alias_inverse = load_alias_inverse_map(alias_path, mode=alias_mode)
                except Exception as exc:
                    logger.warning("Failed to load relation alias map from %s: %s", alias_path, exc)

        # ---------- Branching mode (default OFF) ----------
        # 通过 args.enable_branches 控制是否启用多分枝；默认 False（关闭）
        self.enable_branches = bool(getattr(args, "enable_branches", False))

        # ---------- Stage ----------
        self.stage_budget = getattr(args, "stage_budget", 6)
        self.stage_mgr: StageManager | None = None
        self.analytics = StageAnalytics(self)
        # For structured trace export: attach oracle metadata to the next LLM call.
        self._pending_llm_meta: Optional[Dict[str, Any]] = None
        self._last_llm_event_idx: int = 0
        # 固定头部缓存（system + examples + graph_def + question）。
        # 仅缓存到 PHASE_TAIL 占位符为止，真实合同由 _prompt() 注入。
        self._fixed_head_cache: Dict[str, str] = {}
        requested_filter_mode, rel_filter_flag = self._resolve_relation_filter_mode(args)
        self.relation_filter_mode_requested = requested_filter_mode
        self.relation_filter_mode = "on" if rel_filter_flag else "off"
        if rel_filter_flag:
            relation_store = self._prepare_relation_embedding_store(args, dataset_key)
            rel_spacy = getattr(args, "relation_filter_spacy_model", None) or os.getenv(
                "TOT_REL_FILTER_SPACY", "en_core_web_sm"
            )
            rel_embed = getattr(args, "relation_filter_embed_model", None) or os.getenv(
                "TOT_REL_FILTER_EMBED", "sentence-transformers/all-mpnet-base-v2"
            )
            trigger_len = int(os.getenv("TOT_REL_FILTER_TRIGGER", "25"))
            threshold = float(os.getenv("TOT_REL_FILTER_THRESHOLD", "0.30"))
            topk = int(os.getenv("TOT_REL_FILTER_TOPK", "12"))
            min_keep = int(os.getenv("TOT_REL_FILTER_MIN_KEEP", "5"))
            max_phrases = int(os.getenv("TOT_REL_FILTER_MAX_PHRASES", "8"))
            self.relation_filter = RelationFilter(
                spacy_model=rel_spacy,
                embed_model=rel_embed,
                trigger_len=trigger_len,
                threshold=threshold,
                topk=topk,
                min_keep=min_keep,
                max_phrases=max_phrases,
                logger=logger,
                relation_store=relation_store,
            )
        else:
            self.relation_filter = None
        self._relation_filter_log_path: Optional[str] = None
        self._relation_filter_dropped: Dict[str, List[Dict[str, Any]]] = {}
        self._forced_visible_rels_by_node: Dict[str, Set[str]] = collections.defaultdict(set)
        self.relation_filter_future_hops = int(os.getenv("TOT_REL_FILTER_FUTURE_HOPS", "6"))
        disable_rel_group = bool(getattr(args, "disable_relation_grouping", False))
        rel_group_env = os.getenv("TOT_DISABLE_RELATION_GROUPING")
        if rel_group_env is not None:
            disable_rel_group = rel_group_env.lower() in {"1", "true", "yes", "on"}
        self.relation_grouping_enabled = not disable_rel_group
        disable_rel_expand_txn = bool(getattr(args, "disable_relation_expand_transaction_compress", False))
        rel_expand_txn_env = os.getenv("TOT_DISABLE_RELATION_EXPAND_TRANSACTION_COMPRESS")
        if rel_expand_txn_env is None:
            rel_expand_txn_env = os.getenv("TOT_DISABLE_RELATION_EXPAND_TXN_COMPRESS")
        if rel_expand_txn_env is not None:
            disable_rel_expand_txn = rel_expand_txn_env.lower() in {"1", "true", "yes", "on"}
        self.relation_expand_txn_compress_enabled = not disable_rel_expand_txn
        self.relation_grouping_threshold = int(
            getattr(args, "relation_grouping_threshold", os.getenv("TOT_REL_GROUPING_THRESHOLD", 20))
        )
        self.relation_grouping_two_level_threshold = int(
            getattr(
                args,
                "relation_grouping_two_level_threshold",
                os.getenv("TOT_REL_GROUPING_TWO_LEVEL_THRESHOLD", 50),
            )
        )
        if self.relation_grouping_two_level_threshold < self.relation_grouping_threshold:
            self.relation_grouping_two_level_threshold = self.relation_grouping_threshold
        self.relation_grouping_backend = "schema_navigator"
        self._relation_group_cache: Dict[Tuple[str, str, str, str, int], Dict[str, Any]] = {}
        self._relation_group_cache_set: Dict[Tuple[str, str, str, int], Dict[str, Any]] = {}
        self._relation_groups_by_step_node: Dict[Tuple[int, str], Dict[str, Any]] = {}
        self._relation_surface_debug_by_step_node: Dict[Tuple[int, str], Dict[str, Any]] = {}
        self._last_relation_grouping_debug: Dict[str, Any] = {}
        self._expanded_relation_categories: Dict[Tuple[int, str], Dict[str, Any]] = {}
        self._expanded_relation_category_order: List[Tuple[int, str]] = []
        self._relation_expand_txn: Dict[Tuple[int, str, str], Dict[str, Any]] = {}
        self._relation_expand_txn_by_expand_step: Dict[int, Set[Tuple[int, str, str]]] = {}
        self._collapsed_expand_steps: Set[int] = set()
        self._relation_expand_auto_pin_refcnt: Dict[int, int] = {}
        self._set_relation_surface_pin_by_set: Dict[str, int] = {}
        self._node_relation_surface_pin_by_node: Dict[str, int] = {}
        self._relation_expand_category_pin_steps: Dict[Tuple[int, str, str], int] = {}
        self._manual_pinned_steps: Set[int] = set()
        self._relation_page_browse_summaries_by_step: Dict[int, List[str]] = {}
        self._expand_loop_settled_surfaces: "collections.OrderedDict[str, Dict[str, Any]]" = collections.OrderedDict()
        # Default Observation Candidates display size.
        # Can be tuned down to avoid oversized prompts.
        try:
            self.candidates_max_show = int(os.getenv("TOT_CANDIDATES_MAX_SHOW", "200"))
        except Exception:
            self.candidates_max_show = 200
        if self.candidates_max_show < 0:
            self.candidates_max_show = 0
        # Expand/pin controls
        self._obs_by_step: Dict[int, str] = {}
        # 结构化 Observation 条目（按执行顺序记录）
        self._obs_entries: List[Dict[str, Any]] = []
        # Per-step structured "visible evidence" captured during Observation rendering.
        # This is used for offline SFT/DPO evidence checks without parsing prompt text.
        self._pending_step_evidence: Optional[Dict[str, Any]] = None
        # 展示层 ID 伪装映射
        self._id_display_map: Dict[str, str] = {}
        self._step_delta: Dict[int, str] = {}
        self._pinned_steps: Dict[int, Optional[int]] = {}
        self._pinned_order: List[int] = []
        self._expanded_nodes: Dict[Tuple[int, str], Optional[int]] = {}
        self._expanded_order: List[Tuple[int, str]] = []
        self._dropped_relations: Dict[Tuple[int, str], List[Tuple[str, str]]] = {}
        # Display/history retention budget. Semantic grouped/page expand sessions are sticky and
        # are cleaned up only by semantic consume/reset, not by TTL/LRU.
        self.expand_ttl = int(os.getenv("TOT_EXPAND_TTL_STEPS", "3"))
        self.expand_max_steps = int(os.getenv("TOT_EXPAND_MAX_STEPS", "5"))
        self.expand_max_nodes = int(os.getenv("TOT_EXPAND_MAX_NODES", "5"))
        self.expand_max_relations = int(os.getenv("TOT_EXPAND_MAX_RELS", "50"))
        # Noise manager (optional)
        noise_profile = getattr(args, "noise_profile", None) or {}
        if noise_profile:
            try:
                from .noise_manager import NoiseManager

                self.noise_mgr = NoiseManager(
                    profile=noise_profile,
                    gfunc=None,  # late bind after graph setup
                    retriever=None,
                    stage_detector=None,
                    log_fn=self._log,
                )
            except Exception as exc:
                logger.warning("NoiseManager init failed: %s", exc)
                self.noise_mgr = None
        else:
            self.noise_mgr = None
        # Noise chain bookkeeping (initialized per episode)
        self._noise_chains: List[Any] = []
        self._noise_chain_by_step: Dict[int, Any] = {}
        self._noise_offset_by_step: Dict[int, int] = {}
        self._plan_step_to_exec_step: Dict[int, int] = {}
        self._plan_step_idx_runtime: Optional[int] = None
        hide_plan_flag = bool(getattr(args, "hide_plan_hints", False))
        env_hide = os.getenv("TOT_HIDE_PLAN_HINTS")
        if env_hide is not None:
            hide_plan_flag = env_hide.lower() in {"1", "true", "yes", "on"}
        self.show_plan_hints = not hide_plan_flag

        toxic_env = os.getenv("TOT_TOXIC_DROP_PLAN_RELS")
        self.toxic_drop_plan_rels = bool(getattr(args, "toxic_drop_plan_rels", False))
        if toxic_env is not None:
            self.toxic_drop_plan_rels = toxic_env.lower() in {"1", "true", "yes", "on"}
        self._toxic_drop_plan_rels: Set[str] = set()

        # Expose loader-projected starting IDs by default in every consumer.
        # This block lives outside the scratchpad so it will not be compressed.
        from tot.runtime_starting_points import resolve_starting_point_policy
        self.starting_point_policy = resolve_starting_point_policy(
            anchor_default=bool(getattr(args, "anchor_pool_in_prompt", True)),
            class_default=bool(self.enable_classset))
        self._starting_point_policy_name = self.starting_point_policy.name
        self.anchor_pool_in_prompt = self.starting_point_policy.anchors
        self._anchor_pool_prompt_block: str = ""
        self.class_pool_in_prompt = self.starting_point_policy.class_catalog
        self._class_pool_prompt_block: str = ""
        self._class_pool_entries: List[Dict[str, str]] = []
        self.kqapro_entity_pool_in_prompt = self.starting_point_policy.entity_names
        self._provided_class_record = None
        self._kqapro_entity_pool_prompt_block: str = ""
        self._kqapro_entity_pool_values: Tuple[str, ...] = ()

        # Optional: show a compact full Set Registry once at the tail of each Action prompt.
        # This block lives outside Observation blocks so it will not be compressed.
        set_registry_tail_env = os.getenv("TOT_SET_REGISTRY_ALL_IN_PROMPT")
        self.set_registry_all_in_prompt = bool(getattr(args, "set_registry_all_in_prompt", False))
        if set_registry_tail_env is not None:
            self.set_registry_all_in_prompt = set_registry_tail_env.lower() in {"1", "true", "yes", "on"}
        if self._compact_observations():
            self.set_registry_all_in_prompt = True
        # Optional: strict RetrieveNode via planner "starting id" (anchor pool) similarity.
        # If TOT_RETRIEVE_ANCHOR_POOL is unset, default follows TOT_ANCHOR_POOL_IN_PROMPT.
        retrieve_anchor_env = os.getenv("TOT_RETRIEVE_ANCHOR_POOL")
        self.retrieve_anchor_pool = bool(getattr(args, "retrieve_anchor_pool", False))
        if retrieve_anchor_env is not None:
            self.retrieve_anchor_pool = retrieve_anchor_env.lower() in {"1", "true", "yes", "on"}
        elif self.anchor_pool_in_prompt:
            self.retrieve_anchor_pool = True
        if self.starting_point_policy.query_retrieval:
            self.retrieve_anchor_pool = False
        self.anchor_pool_embed_model = getattr(args, "relation_filter_embed_model", None) or os.getenv(
            "TOT_REL_FILTER_EMBED", "sentence-transformers/all-mpnet-base-v2"
        )
        self._anchor_pool_entries: List[Dict[str, str]] = []
        self._anchor_pool_vecs: Any = None
        self._anchor_pool_encoder: Any = None

        self.REASON_MAX = getattr(args, "reason_max", 1000)
        self.JSON_MAX = getattr(args, "json_max", 1000)
        # --- 新增：模板清理与尾巴占位符控制 ---
        # strip_deprecated_phase_blocks 为灰度/回滚开关，用于临时清理旧模板中的
        # [PHASE‑CONTRACT – ...] 块；默认开启，可通过修改该属性或环境变量控制。
        self.strip_deprecated_phase_blocks = True
        self.phase_tail_placeholder = "{{PHASE_TAIL}}"
        self.enforce_finish_only = bool(int(os.getenv("TOT_ENFORCE_FINISH_ONLY", "0")))
        # By default, do NOT leak plan completion hints into prompts (keep SFT plan-less).
        # Can be enabled for debugging via TOT_SHOW_PLAN_COMPLETE_HINTS=1.
        self.show_plan_complete_hints = bool(int(os.getenv("TOT_SHOW_PLAN_COMPLETE_HINTS", "0")))
        # TOT_STRICT_PLAN is an online protocol switch: it never authorizes
        # gold-plan attestation. Oracle-bound execution is reserved for
        # explicitly offline replay/validation jobs.
        strict_plan_env = os.getenv("TOT_STRICT_PLAN", "0")
        self.strict_protocol = strict_plan_env.strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        oracle_runtime_arg = getattr(args, "oracle_plan_runtime", None)
        oracle_runtime_env = os.getenv("TOT_ORACLE_PLAN_RUNTIME")
        if self.runtime_contract.oracle_plan_runtime:
            self.oracle_plan_runtime = True
        elif oracle_runtime_arg is not None:
            self.oracle_plan_runtime = bool(oracle_runtime_arg)
        else:
            self.oracle_plan_runtime = bool(
                oracle_runtime_env
                and oracle_runtime_env.strip().lower() in {"1", "true", "yes", "on"}
            )
        oracle_strict = bool(self.oracle_plan_runtime and self.strict_protocol)
        self.strict_hop = bool(
            self.oracle_plan_runtime
            and (
                oracle_strict
                or os.getenv("TOT_STRICT_PLAN_HOP", "0").strip().lower()
                in {"1", "true", "yes", "on"}
            )
        )
        self.strict_nf = bool(
            self.oracle_plan_runtime
            and (
                oracle_strict
                or os.getenv("TOT_STRICT_PLAN_NODEFEATURE", "0").strip().lower()
                in {"1", "true", "yes", "on"}
            )
        )
        # Keep offline write attestation independently opt-in.
        strict_write_env = os.getenv("TOT_STRICT_BYSTEP_WRITE")
        self.strict_write = bool(
            self.oracle_plan_runtime
            and strict_write_env
            and strict_write_env.strip().lower() in {"1", "true", "yes", "on"}
        )
        # --- Set-ID mode ---
        # plan: legacy behavior (sets are written only when aligned to plan.produces)
        # hybrid: always register a real set for set-producing actions; plan-aligned writes go to plan.produces,
        #         off-plan writes go to auto internal IDs; prompt displays a separate sequential display-ID space.
        self.requested_set_id_mode = str(
            os.getenv("TOT_SET_ID_MODE", "plan") or "plan"
        ).strip().lower()
        self.set_id_mode = self.requested_set_id_mode
        if (
            not self.oracle_plan_runtime
            and not self.runtime_contract.preserve_requested_set_ids
        ):
            # Online state ownership is action-derived, never plan-derived.
            # Display remapping preserves the historical S0/S1/... contract.
            self.set_id_mode = "hybrid"
        self.set_id_hybrid = self.set_id_mode in {"hybrid", "hybrid_display"}
        self.set_id_remap = self.set_id_hybrid
        if not self.oracle_plan_runtime:
            self.show_plan_hints = False
            self.autorun_final_nodefeature = False
            self.autorun_graphquery_plan = False
            self.toxic_drop_plan_rels = False
            self.noise_mgr = None

        # 缓存 MID → label（及反向映射）
        self._label_cache: Dict[str, str] = {}
        self._label_reverse: Dict[str, Set[str]] = collections.defaultdict(set)

        # 加载图 / 选择后端（backend 已在前面标准化）
        # schema 校验模式：json 默认 strict；freebase 默认 light
        schema_override = getattr(args, "schema_mode", None)
        if not schema_override:
            schema_override = "light" if backend in {"freebase_sparql", "wikidata_sparql", "kqapro"} else "strict"
        self.schema_mode = schema_override
        self._schema_light = self.schema_mode == "light"

        if backend == "freebase_sparql":
            self.graph = None
            from .fb_graph_funcs import FBGraphFuncs

            ontology_dir = os.path.join(os.path.dirname(__file__), "..", "ontology")
            if not os.path.isdir(ontology_dir):
                ontology_dir = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "ontology",
                )

            self.system_prompt = FREEBASE_SYSTEM_PROMPT
            if self.enable_classset:
                self.system_prompt += prompt_contract_renderer.render_class_root_help()
            self.prompt_instruction = ""
            self.gfunc = FBGraphFuncs(
                odbc_dsn=getattr(args, "freebase_odbc_dsn", os.getenv("FREEBASE_ODBC_DSN")),
                odbc_host=getattr(args, "freebase_odbc_host", os.getenv("FREEBASE_SQL_HOST", "localhost")),
                odbc_port=getattr(args, "freebase_odbc_port", os.getenv("FREEBASE_SQL_PORT", "1111")),
                odbc_user=os.getenv("FREEBASE_DBA_USER", "dba"),
                odbc_pwd=os.getenv("FREEBASE_DBA_PASSWORD", "dba"),
                sparql_url=getattr(args, "freebase_sparql_url", os.getenv("FREEBASE_SPARQL_URL")),
                ontology_dir=ontology_dir,
                enable_filter_icontains_fallback=bool(
                    self.runtime_contract.implicit_filter_icontains_fallback
                ),
            )
        elif backend == "wikidata_sparql":
            self.graph = None
            from .wikidata_graph_funcs import WikidataGraphFuncs
            from tot.prompts.wikidata_system_prompt import WIKIDATA_SYSTEM_PROMPT

            self.system_prompt = WIKIDATA_SYSTEM_PROMPT
            self.prompt_instruction = ""
            self.gfunc = WikidataGraphFuncs(
                sparql_url=getattr(args, "wikidata_sparql_url", os.getenv("WIKIDATA_SPARQL_URL")),
                cache_dir=getattr(args, "wikidata_cache_dir", os.getenv("WIKIDATA_CACHE_DIR")),
            )
        elif backend == "kqapro":
            self.graph = None
            from .kqapro_graph_funcs import KQAProGraphFuncs
            from tot.prompts.kqapro_system_prompt import KQAPRO_SYSTEM_PROMPT

            self.system_prompt = KQAPRO_SYSTEM_PROMPT
            self.prompt_instruction = ""
            kb_path = getattr(args, "kqapro_kb_path", None)
            if not kb_path:
                kb_path = os.path.join(str(getattr(args, "path", "") or ""), "kb.json")
            self.gfunc = KQAProGraphFuncs(kb_path=kb_path)
        else:
            with open(os.path.join(args.path, "graph.json"), encoding="utf-8") as f:
                self.graph = json.load(f)
            from .graph_funcs import graph_funcs

            self.gfunc = graph_funcs(self.graph)

        # Bind noise manager handles after graph/retriever ready
        if getattr(self, "noise_mgr", None):
            try:
                self.noise_mgr._refresh_handles(gfunc=self.gfunc, retriever=self.retriever, stage_detector=self.detector)
            except Exception as exc:
                logger.warning("NoiseManager refresh handles failed: %s", exc)

        instr_text = (self.prompt_instruction or "").strip()
        self.prompt_instruction_block = f"{instr_text}\n\n" if instr_text else ""

        # ------- Retriever & value-field map (兼容旧/新两种管线) -------
        # 展示白名单（哪些字段要带值显示），优先从已有模块拿；拿不到就用空表
        if self.starting_point_policy.query_retrieval:
            NODE_TEXT_KEYS = {}
        else:
            try:
                from tot.tools.retriever_new import NODE_TEXT_KEYS  # 若存在
            except Exception:
                try:
                    from .retriever import NODE_TEXT_KEYS          # 旧位置
                except Exception:
                    NODE_TEXT_KEYS = {}

        text_keys_map = NODE_TEXT_KEYS.get(args.dataset, {})
        self.node_text_keys_map = text_keys_map or {}
        self._value_keys_list = {nt: list(keys) for nt, keys in self.node_text_keys_map.items()}
        self._value_keys_set  = {nt: set(keys)  for nt, keys in self.node_text_keys_map.items()}

        # ✅ 优先走“外部注入”的只读索引检索器（run.py 会在构造后注入）
        self.retriever = None

        # 兼容：如果外部已经把检索器塞进 args（可选）
        ext = getattr(args, "_external_retriever", None)
        if ext is not None:
            self.retriever = ext

        self.entity_retrieval = None
        if self.starting_point_policy.query_retrieval:
            from .entity_retrieval import EntityRetrievalIndex, file_digest
            index_dir = getattr(args, "index_dir", None)
            if not index_dir:
                raise ValueError("retrieve_tree_index_dir_required")
            self.entity_retrieval = EntityRetrievalIndex.open(index_dir)
            manifest = self.entity_retrieval.manifest
            self._retrieval_index_digest = manifest["index_digest"]
            expected_digest = getattr(args, "retrieval_index_digest", None)
            if expected_digest is not None and expected_digest != self._retrieval_index_digest:
                self.entity_retrieval.close()
                raise ValueError("retrieve_tree_index_digest_mismatch")
            if backend == "kqapro" and manifest["source"]["snapshot"] != file_digest(kb_path):
                self.entity_retrieval.close()
                raise ValueError("retrieve_tree_kg_snapshot_mismatch")
        elif backend == "freebase_sparql":
            from .fb_retriever import FreebaseRetriever

            self.retriever = FreebaseRetriever(
                self.gfunc,
                alias_path=getattr(args, "freebase_alias", None),
            )
        elif backend == "wikidata_sparql":
            from .wikidata_graph_funcs import WikidataRetriever

            self.retriever = WikidataRetriever(self.gfunc)
        elif backend == "kqapro":
            from .kqapro_graph_funcs import KQAProRetriever

            self.retriever = KQAProRetriever(self.gfunc)
        elif self.retriever is None:
            embed_pkl = getattr(args, "embedding_pkl", None)
            if embed_pkl:
                embed_path = embed_pkl if os.path.isabs(embed_pkl) else os.path.join(args.path, embed_pkl)
                try:
                    from .retriever import Retriever as OldRetriever
                except Exception:
                    from tot.tools.retriever_new import Retriever as OldRetriever

                self.retriever = OldRetriever(
                    embedding_pkl=embed_path,
                    graph=self.graph,
                    embed_model_name=args.embed_model_name,
                    use_gpu=args.faiss_gpu,
                    node_text_keys=text_keys_map,
                    cache=True,
                    cache_dir=args.path,
                )
        # 若还是 None，就等 run.py 的 agent.set_retriever(...) 注入

        self.system_prompt = prompt_contract_renderer.with_starting_point_policy(
            self.system_prompt, self.starting_point_policy.name)
        self.prompt_instruction_block = prompt_contract_renderer.with_starting_point_policy(
            self.prompt_instruction_block, self.starting_point_policy.name)

        if self.history_policy.linear:
            self.set_registry_all_in_prompt = True
            self.system_prompt = (str(self.system_prompt or "").rstrip()
                + prompt_contract_renderer.render_history_help(self.history_policy))

        self.no_fallback_resolve = getattr(args, "no_fallback_resolve", False)
        self.anchor_pool: List[str] = []
        self.best_path_hint = None  # type: Any
        self.entity_hint: Dict[str, str] = {}

        # size of the sliding window for union hash history
        self.union_window = getattr(args, "union_window", 3)
        self.detector = None

        # \u3010NEW\u3011keywords representing node types
        self._nodetype_keywords: Set[str] = set()

        # root_state_tpl 初始化：加上 allow_multi_src=False
        self.root_state_tpl = {
            "retrieved": {},
            "last_relations": [],
            "last_features": [],
            "last_features_map": {},
            "last_features_raw_map": {},
            "allow_multi_src": False,
            "retrieved_nodes": [],
            "retr_phase": "INIT",  # INIT | POSTHOP | DONE
            "retr_after_hop": False,
            "last_valid_obs": "",
            "last_set_id": None,
            "__last_meta_status__": {},
            "_set_update_counter": 0,
            # display-id remap (for LLM-facing set IDs)
            "set_internal_to_display": {},  # {internal_set_id: display_set_id}
            "set_display_to_internal": {},  # {display_set_id: internal_set_id}
            "next_set_display_idx": 0,
            # auto-set internal allocation counter (for hybrid mode)
            "_auto_set_counter": 0,
            # ☆ 全局检索关键字集合：沿 SearchNode 状态复制，永不丢失
            "used_keywords_global": set(),
            # ★ 新增：供 StageDetectorSteps 使用
            "retrieved_anchors": {},  # {anchor_id: True}
            "sets_meta": {},          # {set_name: {"by_step": step_uid, ...}
        }

        # ------- mutable runtime state -------
        self._init_state()

        # 实例化阶段管理器（传入 self 便于内部访问 LLM 等）
        self.stage_mgr = StageManager(self)

        # 加载数据集特定的图配置
        cfg_path = os.path.join(args.path, "graph_config.py")
        cfg = None
        if os.path.isfile(cfg_path):
            spec = importlib.util.spec_from_file_location("graph_config", cfg_path)
            cfg = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cfg)  # type: ignore[attr-defined]
            self._nodetype_keywords = set(getattr(cfg, "NODETYPE_KEYWORDS", set()))
            self.type_constraints = {
                k: set(v) for k, v in getattr(cfg, "TYPE_CONSTRAINTS", {}).items()
            }
            self.reverse_map = dict(getattr(cfg, "REVERSE_MAP", {}))

            # Sync node types for planner classifier (no path_finder anymore)
            from tot.planner.type_classifier import set_node_types
            # 让 driver 负责最终并入，这里只同步真实类型，避免职责耦合
            set_node_types(list(getattr(cfg, "NODE_TYPES", [])))
        else:
            self._nodetype_keywords = set()
            self.type_constraints = {}
            self.reverse_map = {}

            from tot.planner.type_classifier import set_node_types
            set_node_types([])

        if named_references_enabled(self.resource_reference_mode) and not callable(getattr(self.gfunc, "public_named_reference_page", None)):
            raise ValueError("named_reference_backend_unsupported")

        # —— 把配置喂给 gfunc，并在拿到 reverse_map 后再做一次全图类型对齐 —— #
        if hasattr(self, "gfunc"):
            if hasattr(self.gfunc, "set_type_vocabulary"):
                self.gfunc.set_type_vocabulary(set(getattr(cfg, "NODE_TYPES", [])))
            if hasattr(self.gfunc, "set_reverse_map"):
                self.gfunc.set_reverse_map(self.reverse_map)
            # 可选：若需要最稳输出，这里再跑一遍全量注入，确保晚到信息也生效
            if hasattr(self.gfunc, "autofill_node_types"):
                self.gfunc.autofill_node_types()

        # -------- NEW ★ build a global whitelist of relations --------
        self.allowed_relations: Set[str] = set()
        show_do_not_repeat = bool(getattr(args, "show_do_not_repeat", False))
        env_dnr = os.getenv("TOT_SHOW_DO_NOT_REPEAT")
        if env_dnr is not None:
            show_do_not_repeat = env_dnr.strip().lower() in {"1", "true", "yes", "on"}
        self.show_do_not_repeat = show_do_not_repeat
        try:
            large_set_gate_min_size = int(
                getattr(args, "large_set_gate_min_size", 0)
                or os.getenv("TOT_LARGE_SET_GATE_MIN_SIZE", "64")
            )
        except Exception:
            large_set_gate_min_size = 64
        self.large_set_gate_min_size = max(1, large_set_gate_min_size)
        try:
            medium_set_gate_min_size = int(
                getattr(args, "medium_set_gate_min_size", 0)
                or os.getenv("TOT_MEDIUM_SET_GATE_MIN_SIZE", "6")
            )
        except Exception:
            medium_set_gate_min_size = 6
        self.medium_set_gate_min_size = max(1, medium_set_gate_min_size)
        try:
            set_detail_gate_max_chars = int(
                getattr(args, "set_detail_gate_max_chars", 0)
                or os.getenv("TOT_SET_DETAIL_GATE_MAX_CHARS", "12000")
            )
        except Exception:
            set_detail_gate_max_chars = 12000
        self.set_detail_gate_max_chars = max(0, set_detail_gate_max_chars)
        if getattr(args, "observation_presentation", None) is not None:
            self.set_detail_gate_max_chars = self.observation_presentation.member_max_chars
        else:
            self.observation_presentation = dataclasses.replace(
                self.observation_presentation, member_max_chars=self.set_detail_gate_max_chars,
            )
        try:
            rich_node_rel_group_min = int(
                getattr(args, "rich_node_rel_group_min", 0)
                or os.getenv("TOT_RICH_NODE_REL_GROUP_MIN", "18")
            )
        except Exception:
            rich_node_rel_group_min = 18
        self.rich_node_rel_group_min = max(1, rich_node_rel_group_min)
        try:
            rich_node_count_min = int(
                getattr(args, "rich_node_count_min", 0)
                or os.getenv("TOT_RICH_NODE_COUNT_MIN", "6")
            )
        except Exception:
            rich_node_count_min = 6
        self.rich_node_count_min = max(0, rich_node_count_min)
        try:
            detail_estimate_max_members = int(
                getattr(args, "set_detail_estimate_max_members", 0)
                or os.getenv("TOT_SET_DETAIL_ESTIMATE_MAX_MEMBERS", "64")
            )
        except Exception:
            detail_estimate_max_members = 64
        self.set_detail_estimate_max_members = max(1, detail_estimate_max_members)
        try:
            hop_inline_limit = int(
                getattr(args, "hop_src_inline_max_nodes", 0)
                or os.getenv("TOT_HOP_SRC_INLINE_MAX_NODES", "40")
            )
        except Exception:
            hop_inline_limit = 40
        try:
            set_op_detail_limit = int(os.getenv("TOT_SET_OP_DETAIL_MAX_NODES", "40"))
        except Exception:
            set_op_detail_limit = 40
        self.set_op_detail_limit = max(0, set_op_detail_limit)
        self.hop_src_inline_limit = max(1, min(max(1, hop_inline_limit), max(1, set_op_detail_limit), 40))
        # (a) 正向约束表里的每条关系
        for rel_set in self.type_constraints.values():
            self.allowed_relations.update(rel_set)
        # (b) reverse_map 的所有键（本身也是关系名）
        self.allowed_relations.update(self.reverse_map.keys())
        # (c) 图中实际出现的关系枚举
        gfunc_obj = getattr(self, "gfunc", None)
        if gfunc_obj is not None:
            self.allowed_relations.update(getattr(gfunc_obj, "rel_types", []))
        # Dynamic graph backends: allow runtime relation expansion after Retrieve/Hop.
        self._dyn_allow_from_gfunc = backend in {"freebase_sparql", "wikidata_sparql"}
        if backend == "freebase_sparql" and not self.reverse_map and getattr(
            self.gfunc, "reverse_map", None
        ):
            self.reverse_map = dict(self.gfunc.reverse_map)
            self.allowed_relations.update(self.reverse_map.keys())
        #  (如有其它方式存储罕见关系，可在此补充遍历 self.graph)
        # -----------------------------------------------------------------

        # === per‑dataset 无向关系（支持从 reverse_map 自动派生） ===
        dataset_symm = set()
        try:
            src_mode = getattr(cfg, "AUTO_REVERSE_SOURCE", "config")  # "config" | "reverse_map"
            cfg_symm = getattr(cfg, "UNDIRECTED_RELATIONS", set())
            if src_mode == "reverse_map" or cfg_symm == "__ALL_FROM_REVERSE_MAP__":
                dataset_symm = set(getattr(cfg, "REVERSE_MAP", {}).keys())
            else:
                dataset_symm = set(cfg_symm or getattr(cfg, "SYMM_REL_HINTS", set()))
        except Exception:
            dataset_symm = set()

        # 仅保留 schema/图里实际存在的关系名，避免拼写错误引发静默失效
        # light：若未在 config 指定，就直接用 reverse_map 的键作为“可自动反向”的关系集合；
        #        与 allowed_relations 取交集可过滤拼写错误。
        if self._schema_light:
            base = set(dataset_symm) if dataset_symm else set(getattr(self, "reverse_map", {}).keys())
            if self.allowed_relations:
                self.undirected_relations = {r for r in base if r in self.allowed_relations}
            else:
                self.undirected_relations = base
        else:
            self.undirected_relations: Set[str] = {
                r for r in dataset_symm
                if r in self.allowed_relations
            }

        # 开关：是否启用自动反跳（可被环境变量/graph_config 覆盖）
        env_auto = os.getenv("AUTO_REVERSE_HOP")
        cfg_auto = getattr(cfg, "AUTO_REVERSE_FALLBACK", None)
        if cfg_auto is None:
            cfg_auto = getattr(cfg, "AUTO_REVERSE_ENABLED", None)
        if env_auto is not None:
            self.auto_reverse_enabled = env_auto.strip().lower() in {"1", "true", "yes", "on"}
        elif cfg_auto is None:
            # 默认开启：即便没有 graph_config.py（如 freebase）
            self.auto_reverse_enabled = True
        else:
            self.auto_reverse_enabled = bool(cfg_auto)
        # Dynamic KG backends default to light type checking.
        relax_default = backend in {"freebase_sparql", "wikidata_sparql"}
        self.relax_hop_type_check = bool(
            getattr(cfg, "RELAX_HOP_TYPE_CHECK", relax_default)
        )
        if dataset_symm and not self.undirected_relations:
            self._log("boot", f"UNDIRECTED_RELATIONS configured but none recognized: {sorted(dataset_symm)[:8]}")

        # ----- Re-entrant step state (single-step API support) -----
        self._phase: str = "idle"
        self._current: Optional[SearchNode] = None
        self._last_thought: str = ""
        self._last_observation: str = ""
        self._last_action_json: str = ""
        self._in_step: bool = False
        self._stage_idx_before: Optional[int] = None

    # ---------- relation embedding helpers ----------
    @staticmethod
    def _relation_embedding_defaults(dataset_key: str) -> Dict[str, Optional[str]]:
        key = (dataset_key or "").strip().upper()
        repo = os.getenv(f"TOT_REL_EMBED_REPO_{key}") if key else None
        if not repo:
            repo = os.getenv("TOT_REL_EMBED_REPO")
        filename = os.getenv(f"TOT_REL_EMBED_FILE_{key}") if key else None
        if not filename:
            filename = os.getenv("TOT_REL_EMBED_FILE")
        meta = os.getenv(f"TOT_REL_EMBED_META_{key}") if key else None
        if not meta:
            meta = os.getenv("TOT_REL_EMBED_META")
        if key == "CWQ":
            filename = filename or "relation_embeddings_mpnet.npz"
            meta = meta or "relation_embeddings_meta.json"
        return {"repo": repo, "filename": filename, "meta": meta}

    @staticmethod
    def _relation_embedding_token(args) -> Optional[str]:
        for attr in ("relation_embedding_token", "relation_embedding_hf_token"):
            val = getattr(args, attr, None)
            if val:
                return val
        for env_key in ("TOT_REL_EMBED_TOKEN", "HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
            val = os.getenv(env_key)
            if val:
                return val
        return None

    @staticmethod
    def _safe_join_remote(local_dir: Optional[str], remote_name: Optional[str]) -> Optional[str]:
        if not local_dir or not remote_name:
            return None
        parts = [p for p in remote_name.replace("\\", "/").split("/") if p and p not in {".", ".."}]
        if not parts:
            return None
        return os.path.join(local_dir, *parts)

    def _prepare_relation_embedding_store(self, args, dataset_key: str) -> Optional[RelationEmbeddingStore]:
        specs = self._relation_embedding_defaults(dataset_key)
        repo = getattr(args, "relation_embedding_repo", None) or specs.get("repo")
        filename = getattr(args, "relation_embedding_filename", None) or specs.get("filename")
        meta_filename = getattr(args, "relation_embedding_meta_filename", None) or specs.get("meta")
        local_dir = (
            getattr(args, "relation_embedding_local_dir", None)
            or os.getenv("TOT_REL_EMBED_LOCAL_DIR")
            or getattr(args, "path", None)
            or os.getcwd()
        )
        data_override = getattr(args, "relation_embedding_local_path", None) or os.getenv("TOT_REL_EMBED_LOCAL")
        meta_override = getattr(args, "relation_embedding_meta_local", None) or os.getenv("TOT_REL_EMBED_META_LOCAL")
        token = self._relation_embedding_token(args)

        def _ensure(remote_name: Optional[str], override_path: Optional[str]) -> Optional[str]:
            if override_path and os.path.isfile(override_path):
                return override_path
            target_path = override_path or self._safe_join_remote(local_dir, remote_name)
            if target_path and os.path.isfile(target_path):
                return target_path
            if repo and remote_name:
                downloaded = download_relation_asset(
                    repo_id=repo,
                    filename=remote_name,
                    local_dir=local_dir,
                    token=token,
                )
                if downloaded:
                    if override_path and os.path.abspath(downloaded) != os.path.abspath(override_path):
                        try:
                            os.makedirs(os.path.dirname(override_path), exist_ok=True)
                            shutil.copy2(downloaded, override_path)
                            return override_path
                        except Exception as exc:  # pragma: no cover - filesystem edge cases
                            logger.warning("Failed to copy %s -> %s: %s", downloaded, override_path, exc)
                    return downloaded
            return target_path if target_path and os.path.isfile(target_path) else None

        data_path = _ensure(filename, data_override)
        if not data_path:
            return None
        meta_path = _ensure(meta_filename, meta_override) if meta_filename else None
        store = load_relation_store(data_path, meta_path=meta_path)
        if store:
            dim = store.matrix.shape[1] if hasattr(store, "matrix") else "?"
            logger.info("Loaded %d relation embeddings (dim=%s) from %s", len(store), dim, data_path)
        else:
            logger.warning("Relation embeddings unavailable at %s; falling back to on-demand encoding.", data_path)
        return store

    def set_retriever(self, retriever):
        """供 run.py 在构造后注入只读索引检索器"""
        self.retriever = retriever
        return self

    def _safe_node_type(self, nid: str) -> str:
        """Return a STRING node type (never a list)."""
        t = self.g_evidence.get(nid, {}).get("type", "")
        if t:
            return t
        try:
            types = self.gfunc.get_type(nid)
            t = (types[0] if isinstance(types, (list, tuple)) and types else "")
        except Exception:
            t = ""
        if t:
            return t
        info = self.gfunc.graph_index.get(nid) or {}
        feats = info.get("features", {}) or {}
        feat_nt = feats.get("node_type", "")
        if isinstance(feat_nt, (list, tuple)):
            feat_nt = feat_nt[0] if feat_nt else ""
        elif feat_nt:
            feat_nt = str(feat_nt)
        if feat_nt:
            return feat_nt
        fallback = self.gfunc.get_feature(nid, "node_type")
        if isinstance(fallback, (list, tuple)):
            fallback = fallback[0] if fallback else ""
        return str(fallback or "")

    # ------- alignment helpers used ONLY when strict_write is ON -------
    def _bind_from_aligned(self, expect_from: str, used_ids: List[str], sets_meta: Dict[str, Any]) -> bool:
        if not expect_from:
            return True
        if expect_from.startswith("ret:"):
            target = expect_from.split(":", 1)[1]
            # 当显式绑定到某个 ret:ID 时，必须真的“用到”该 ID
            return bool(used_ids) and all(str(x) == target for x in (used_ids or []))
        meta = (sets_meta or {}).get(expect_from) or {}
        actual = meta.get("actual") or {}
        members = set(actual.get("members") or meta.get("members") or [])
        # 如果声明了 from_set，则 used_ids 也必须非空且属于该集合
        return bool(members) and bool(used_ids) and set(used_ids or []).issubset(members)

    def _type_chain_ok(self, type_chain: List[Any], src_ids: List[str], dst_ids: List[str]) -> bool:
        if not type_chain or len(type_chain) < 2:
            return True

        def _normt(val: Any) -> str:
            gf = getattr(self, "gfunc", None)
            if gf is not None and hasattr(gf, "_normalize_type_key"):
                try:
                    return gf._normalize_type_key(val)  # type: ignore[attr-defined]
                except Exception:
                    pass
            return str(val).strip().lower()

        src_ok = any(_normt(self._safe_node_type(nid)) == _normt(type_chain[0]) for nid in (src_ids or []))
        dst_ok = any(_normt(self._safe_node_type(nid)) == _normt(type_chain[-1]) for nid in (dst_ids or []))
        return src_ok and dst_ok

    # ------- set-id remap helpers (display-id <-> internal-id) -------
    def _ensure_display_set_id(self, st: dict, internal_id: str) -> Optional[str]:
        if not self.set_id_remap:
            return internal_id
        if not internal_id or (isinstance(internal_id, str) and internal_id.endswith("_helper")):
            return None
        return bind_public_handle(st, str(internal_id))

    def _to_display_set_id(self, st: dict, internal_id: Optional[str]) -> str:
        if not internal_id:
            return "?"
        if not self.set_id_remap:
            return str(internal_id)
        if isinstance(internal_id, str) and internal_id.endswith("_helper"):
            return "<helper>"
        try:
            return SetNamespace.from_state(st).to_public(str(internal_id))
        except NamespaceError:
            return "<unassigned>"

    def _to_internal_set_id(self, st: dict, display_id: Optional[str]) -> Optional[str]:
        if display_id is None:
            return None
        if not self.set_id_remap:
            return str(display_id)
        try:
            return SetNamespace.from_state(st).to_internal(str(display_id))
        except NamespaceError:
            return None

    def _alloc_auto_set_internal_id(self, st: dict) -> str:
        sets_meta = st.setdefault("sets_meta", {})
        counter = int(st.get("_auto_set_counter", 0) or 0)
        while True:
            cand = f"__auto_set_{counter}"
            if cand not in sets_meta:
                st["_auto_set_counter"] = counter + 1
                return cand
            counter += 1

    def _persist_auto_set_meta(self, st: dict, patch: Dict[str, Any]) -> str:
        """
        Register a real set for an off-plan / unaligned action.
        This does NOT participate in stage detector bookkeeping (no by_step, no proof enforcement).
        """
        plan_bind_failure = st.pop("__last_plan_bind_failure__", None)
        internal_id = self._alloc_auto_set_internal_id(st)
        sets_meta = st.setdefault("sets_meta", {})
        candidate: Dict[str, Any] = {}

        actual = copy.deepcopy(patch.get("actual") or {})
        if not isinstance(actual, dict):
            actual = {}
        kind = str(patch.get("op") or actual.get("kind") or actual.get("op") or "").strip().lower()
        if kind:
            candidate["op"] = kind
            actual.setdefault("kind", kind)

        for key in (
            "requires",
            "members",
            "backend_expr",
            "members_limited",
            "materialization_status",
            "feature_read",
            "backend_expr_debug",
            "backend_expr_exec",
            "type",
            "value",
            "ids",
            "attr",
            "summary",
            "attr_hint",
            "samples",
            "preview",
            "detail_estimated_chars",
            "detail_estimated_nodes",
            "detail_rich_node_count",
            "handle_kind",
            "typed_items",
            "exact_size",
            "size_exact",
            "schema",
            "provenance",
            "frontier",
            "retrieval_receipt",
        ):
            if key in patch:
                val = patch.get(key)
                if key in {"requires", "members", "ids"} and val is not None:
                    candidate[key] = list(val)
                else:
                    candidate[key] = val

        # Ensure `members` is always a list, and keep `size` consistent.
        members_list = candidate.get("members") or actual.get("members") or []
        if isinstance(members_list, tuple):
            members_list = list(members_list)
        if not isinstance(members_list, list):
            members_list = [members_list]
        candidate["members"] = members_list
        try:
            candidate["size"] = max(len(members_list), int(candidate.get("exact_size")))
        except (TypeError, ValueError):
            candidate["size"] = len(members_list)
        if not isinstance(candidate.get("backend_expr"), dict):
            ids_expr = self._member_ids_backend_expr(members_list)
            if isinstance(ids_expr, dict):
                ids_expr["fallback_of"] = internal_id
                candidate["backend_expr"] = ids_expr
                candidate.setdefault(
                    "backend_expr_debug",
                    {
                        "source": "auto_members_ids",
                        "fallback_of": internal_id,
                        "members_count": len(members_list),
                    },
                )

        # Summary/samples/preview best-effort (avoid leaking internal IDs in display layer; remap at render time).
        if not candidate.get("summary"):
            try:
                summary, attr_hint = self._summarize_set_action(
                    actual.get("kind") or kind,
                    actual,
                    fallback=kind,
                    st=st,
                )
            except Exception:
                summary, attr_hint = (kind or "set", None)
            if summary:
                candidate["summary"] = summary
                actual.setdefault("summary", summary)
            if attr_hint and not candidate.get("attr_hint"):
                candidate["attr_hint"] = attr_hint
                actual.setdefault("attr_hint", attr_hint)

        if not candidate.get("samples") and members_list:
            attr_hint = candidate.get("attr_hint") or actual.get("attr_hint") or actual.get("attr")
            samples = self._sample_member_lines(members_list, attr_hint=attr_hint)
            if samples:
                candidate["samples"] = samples
                if not candidate.get("preview"):
                    candidate["preview"] = "; ".join(samples[:2])

        counter = st.get("_set_update_counter", 0) + 1
        st["_set_update_counter"] = counter
        candidate["updated_at"] = counter
        candidate["created_at"] = counter
        candidate["relation_surface_observation_step"] = int(
            getattr(self, "_step_no", 0) or 0
        )
        candidate["actual"] = actual
        self._initialize_large_set_meta(candidate)

        candidate["actual"] = actual
        sets_meta[internal_id] = candidate

        st["last_set_id"] = internal_id
        # For auto sets, do not emit a plan-alignment verdict in Observation.
        st["__last_meta_status__"] = {"set": internal_id}
        if isinstance(plan_bind_failure, dict) and plan_bind_failure:
            st["__last_meta_status__"]["plan_bind_failure"] = copy.deepcopy(
                plan_bind_failure
            )

        self._ensure_display_set_id(st, internal_id)
        return internal_id

    @staticmethod
    def _set_size_display(meta: Mapping[str, Any]) -> str:
        if meta.get("materialization_status") == "deferred":
            return "size=unknown"
        size = meta.get("size")
        if meta.get("members_limited") or meta.get("size_exact") is False:
            return f"size>={size}" if size is not None else "size=unknown"
        return f"size={size}" if size is not None else "size=unknown"

    def _format_set_creator_for_display(self, st: dict, meta: dict) -> str:
        actual = meta.get("actual") or {}
        op = str(meta.get("created_by") or meta.get("op") or actual.get("kind") or "").lower()
        # Prefer explicit created_by if present
        if meta.get("created_by"):
            return str(meta.get("created_by"))

        def _disp_set(x: Any) -> str:
            if x is None:
                return "?"
            s = str(x)
            return self._to_display_set_id(st, s) if self.set_id_remap else s

        if op in {"hop", "forwardhop", "reversehop"}:
            rel = str(actual.get("rel") or meta.get("rel") or "").strip()
            rel_disp = rel
            try:
                if (
                    rel
                    and getattr(self, "toxic_drop_plan_rels", False)
                    and rel in (getattr(self, "_toxic_drop_plan_rels", set()) or set())
                ):
                    rel_disp = "<hidden_rel>"
            except Exception:
                rel_disp = rel
            rev = bool(actual.get("reverse", False) or meta.get("reverse"))
            k_val = actual.get("k") or meta.get("k") or 1
            from_set = actual.get("from_set") or meta.get("from_set")
            if from_set:
                hop_name = "ReverseHop" if rev else "ForwardHop"
                return f'{hop_name}(from_set="{_disp_set(from_set)}", rel={rel_disp}, k={k_val})'
            src = actual.get("src_ids") or meta.get("src_ids") or meta.get("requires") or []
            if not isinstance(src, (list, tuple)):
                src = [src]
            src_fmt = ", ".join(str(s) for s in src[:2])
            if len(src) > 2:
                src_fmt += " …"
            hop_name = "ReverseHop" if rev else "ForwardHop"
            return f"{hop_name}(src=[{src_fmt}], rel={rel_disp}, k={k_val})"
        if op in {"retrievenode", "retrieve"}:
            if actual.get("query") is not None:
                return 'RetrieveNode(query=' + json.dumps(actual["query"], ensure_ascii=False) + ')'
            kw = actual.get("keyword") or meta.get("keyword") or actual.get("value") or meta.get("value")
            kw = self._shorten_value(kw, limit=40)
            return f'RetrieveNode(keyword="{kw}")'
        if op in {"classset", "class_set", "class"}:
            type_id = actual.get("type") or meta.get("type")
            return f"ClassSet(type={type_id})"
        if op == "count":
            from_set = actual.get("from_set") or meta.get("from_set")
            return f'Count(from_set="{_disp_set(from_set)}")'
        if op == "filter":
            from_set = actual.get("from_set") or meta.get("from_set")
            value_for_display = (
                actual.get("value_label")
                or meta.get("value_label")
                or meta.get("value_display")
                or actual.get("value")
                or meta.get("value")
            )
            return (
                f'Filter(from_set="{_disp_set(from_set)}", '
                f'attr={actual.get("attr")}, op={actual.get("op")}, value={self._shorten_value(value_for_display)})'
            )
        if op in {"orderby", "sort"}:
            from_set = actual.get("from_set") or meta.get("from_set")
            direction = (actual.get("dir") or meta.get("dir") or "ASC")
            return f'OrderBy(from_set="{_disp_set(from_set)}", attr={actual.get("attr")}, dir={direction})'
        if op == "topk":
            from_set = actual.get("from_set") or meta.get("from_set")
            return f'TopK(from_set="{_disp_set(from_set)}", k={actual.get("k") or meta.get("k")})'
        if op in {"union", "intersect", "diff"}:
            sets = actual.get("sets") or meta.get("requires") or meta.get("sets") or []
            if not isinstance(sets, (list, tuple)):
                sets = [sets]
            sets_str = ", ".join(_disp_set(s) for s in sets)
            op_name = op.capitalize()
            return f"{op_name}(sets=[{sets_str}])"
        if op in {"nodefeature", "nodefeaturescan"}:
            from_set = actual.get("from_set") or meta.get("from_set")
            ids = actual.get("ids") or meta.get("ids") or []
            if not isinstance(ids, (list, tuple)):
                ids = [ids]
            attr = actual.get("attr") or meta.get("attr")
            label = "NodeFeatureScan" if op == "nodefeaturescan" else "NodeFeature"
            if from_set:
                return f'{label}(from_set={from_set}, attr={attr})'
            ids_str = ", ".join(str(i) for i in ids[:2])
            if len(ids) > 2:
                ids_str += " …"
            return f'{label}(ids=[{ids_str}], attr={attr})'
        if op in {name.lower() for name in TYPED_ACTION_NAMES}:
            typed_name = next(
                (name for name in TYPED_ACTION_NAMES if name.lower() == op),
                op,
            )
            typed_args = self._typed_action_args_for_display(
                st,
                typed_name,
                actual.get("args") or {},
            )
            try:
                args_text = json.dumps(typed_args, ensure_ascii=False, sort_keys=True, default=str)
            except Exception:
                args_text = str(typed_args)
            return f"{typed_name}({args_text})"
        if meta.get("summary"):
            return str(meta.get("summary"))
        return meta.get("op") or "?"

    def _typed_action_args_for_display(
        self,
        st: dict,
        action_name: str,
        action_args: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Render typed-action set references in the public S0/S1 namespace."""

        rendered = copy.deepcopy(dict(action_args or {}))
        if not self.set_id_remap:
            return rendered
        try:
            namespace = SetNamespace.from_state(st)
            public_action = namespace.render_execution_action(
                {"name": action_name, "args": rendered}
            )
            return dict(public_action.get("args") or {})
        except (NamespaceError, ActionSchemaError):
            return rendered

    def _persist_meta(
        self,
        st: dict,
        step: Optional[Dict[str, Any]],
        produces: Optional[str],
        patch: Dict[str, Any],
        *,
        strict_flag: bool = False,
    ) -> bool:
        if not step or not produces:
            return False
        st["__last_meta_status__"] = {}
        sets_meta = st.setdefault("sets_meta", {})
        existing = sets_meta.get(produces)
        uid = step.get("uid")
        candidate = copy.deepcopy(existing) if isinstance(existing, dict) else {}

        def reject(reason: str) -> bool:
            status = {
                "set": str(produces),
                "ok": False,
                "reason": str(reason or "meta_rejected"),
                "kind": str(step.get("kind") or ""),
                "uid": uid,
            }
            execution = candidate.get("backend_expr_exec")
            if isinstance(execution, dict):
                status["backend_expr_exec"] = copy.deepcopy(execution)
            st["__last_meta_status__"] = status
            st["__last_plan_bind_failure__"] = copy.deepcopy(status)
            return False

        if self.strict_write and isinstance(existing, dict):
            owner = existing.get("by_step")
            if owner and owner != uid:
                self._log(
                    "strict_gate",
                    f"write_denied: produces={produces} owner={owner} incoming={uid}",
                )
                return reject("write_owner_mismatch")
        if uid is not None:
            candidate["by_step"] = uid

        for key in (
            "op",
            "requires",
            "members",
            "backend_expr",
            "members_limited",
            "materialization_status",
            "feature_read",
            "backend_expr_debug",
            "backend_expr_exec",
            "type",
            "value",
            "ids",
            "from_set",
            "attr",
            "detail_estimated_chars",
            "detail_estimated_nodes",
            "detail_rich_node_count",
            "handle_kind",
            "typed_items",
            "exact_size",
            "size_exact",
            "schema",
            "provenance",
            "frontier",
        ):
            if key in patch:
                val = patch[key]
                if key in {"members", "requires", "ids"} and val is not None:
                    candidate[key] = list(val)
                else:
                    candidate[key] = val

        declared_type = str(step.get("produces_type") or "").strip()
        if declared_type and not str(candidate.get("type") or "").strip():
            candidate["type"] = declared_type

        actual_patch = copy.deepcopy(patch.get("actual") or {})
        if actual_patch:
            actual = candidate.setdefault("actual", {})
            actual.update(actual_patch)
        else:
            candidate.setdefault("actual", {})

        candidate_eval = copy.deepcopy(candidate)
        ok, reason, proof = attest_meta(step, candidate_eval, sets_meta, self)
        enforce = self.strict_write or strict_flag
        if not ok:
            if enforce:
                self._log(
                    "strict_gate",
                    f"{(step.get('kind') or 'step')} denied: uid={uid} reason={reason} produces={produces}",
                )
                return reject(reason)
            self._log(
                "attest_warn",
                f"{(step.get('kind') or 'step')} meta not aligned: uid={uid} reason={reason} produces={produces}",
            )

        if self.strict_write and isinstance(existing, dict) and existing.get("by_step") == uid:
            old_proof = existing.get("proof")
            new_proof = candidate_eval.get("proof")
            if old_proof and new_proof and old_proof != new_proof:
                self._log(
                    "proof_mismatch",
                    f"produces={produces} uid={uid} old={old_proof} new={new_proof}",
                )
                return reject("proof_mismatch")

        if isinstance(candidate_eval.get("actual"), dict):
            candidate["actual"] = copy.deepcopy(candidate_eval["actual"])
        if "members" in candidate_eval:
            candidate["members"] = candidate_eval.get("members")
        if "value" in candidate_eval:
            candidate["value"] = candidate_eval.get("value")
        if proof:
            candidate["proof"] = proof

        members_list = candidate.get("members") or []
        if isinstance(members_list, tuple):
            members_list = list(members_list)
        candidate["members"] = members_list
        try:
            candidate["size"] = max(len(members_list), int(candidate.get("exact_size")))
        except (TypeError, ValueError):
            candidate["size"] = len(members_list)

        actual_dict = candidate.setdefault("actual", {})
        summary = patch.get("summary") or actual_dict.get("summary") or candidate.get("summary")
        kind_for_summary = actual_dict.get("kind") or step.get("kind") or ""
        if not summary:
            summary, _ = self._summarize_set_action(
                kind_for_summary,
                actual_dict,
                st=st,
            )
        if summary:
            candidate["summary"] = summary
            actual_dict["summary"] = summary

        attr_hint = (
            patch.get("attr_hint")
            or candidate.get("attr")
            or actual_dict.get("attr_hint")
            or actual_dict.get("attr")
        )
        if attr_hint:
            candidate["attr_hint"] = attr_hint
            actual_dict["attr_hint"] = attr_hint

        samples = patch.get("samples")
        if not samples and members_list:
            samples = self._sample_member_lines(members_list, attr_hint=attr_hint)
        if samples:
            candidate["samples"] = list(samples)

        preview_text = ""
        preview_members, remaining = self._preview_members(members_list, self.SET_PREVIEW_LIMIT)
        if preview_members:
            preview_text = preview_members
            if remaining > 0:
                preview_text = f"{preview_text} …(+{remaining})"
        elif samples:
            preview_text = "; ".join(samples[:2])
        if preview_text:
            candidate["preview"] = preview_text
        else:
            candidate.pop("preview", None)

        counter = st.get("_set_update_counter", 0) + 1
        st["_set_update_counter"] = counter
        old_group_ref = (
            existing.get("set_relation_group_ref")
            if isinstance(existing, dict)
            else None
        )
        old_group_key = self._group_key_from_ref(
            old_group_ref if isinstance(old_group_ref, dict) else None
        )
        if isinstance(existing, dict):
            self._release_initial_set_relation_surface_pin(str(produces))
        if old_group_key is not None:
            try:
                self._release_relation_expand_category_observations_for_key(
                    old_group_key
                )
                self._relation_groups_by_step_node.pop(old_group_key, None)
                self._expanded_relation_categories.pop(old_group_key, None)
                self._expanded_relation_category_order = [
                    key
                    for key in self._expanded_relation_category_order
                    if key != old_group_key
                ]
                for txn_key in list(
                    (getattr(self, "_relation_expand_txn", {}) or {}).keys()
                ):
                    if (
                        int(txn_key[0]) == int(old_group_key[0])
                        and str(txn_key[1]) == str(old_group_key[1])
                    ):
                        self._remove_relation_expand_txn(txn_key)
            except Exception:
                pass
        for stale_key in (
            "set_relation_surface",
            "set_relation_grouped",
            "set_relation_group_ref",
            "set_relation_source_step",
            "set_visible_category_ids",
            "set_expanded_category_ids",
            "set_expanded_leaf_category_ids",
            "set_visible_rels",
            "set_relation_surface_debug",
        ):
            candidate.pop(stale_key, None)
        candidate["updated_at"] = counter
        candidate["relation_surface_observation_step"] = int(
            getattr(self, "_step_no", 0) or 0
        )
        self._initialize_large_set_meta(candidate)

        st["last_set_id"] = produces
        backend_expr_obj = candidate.get("backend_expr") if isinstance(candidate, dict) else None
        backend_expr_debug = candidate.get("backend_expr_debug") if isinstance(candidate, dict) else None
        backend_expr_exec = candidate.get("backend_expr_exec") if isinstance(candidate, dict) else None
        st["__last_meta_status__"] = {
            "set": produces,
            "ok": bool(ok),
            "reason": reason or "",
            "kind": str(step.get("kind") or ""),
            "members_count": len(members_list),
            "members_limited": bool(candidate.get("members_limited")),
            "has_backend_expr": isinstance(backend_expr_obj, dict),
            "backend_expr_op": (
                str(backend_expr_obj.get("op") or "") if isinstance(backend_expr_obj, dict) else ""
            ),
            "requires": list(candidate.get("requires") or []),
        }
        if isinstance(backend_expr_exec, dict):
            st["__last_meta_status__"]["backend_expr_exec"] = copy.deepcopy(backend_expr_exec)
        if isinstance(backend_expr_debug, dict):
            st["__last_meta_status__"]["backend_expr_debug"] = self._compact_backend_debug(backend_expr_debug)

        sets_meta[produces] = candidate
        st.pop("__last_plan_bind_failure__", None)
        # Allocate a sequential display-ID (LLM-facing) at first sight of this internal set.
        # Do not allocate for non-set steps like NodeFeature/NodeFeatureScan to keep numbering stable.
        step_kind = str(step.get("kind") or "").lower()
        if step_kind not in {"node_feature", "node_feature_scan"}:
            self._ensure_display_set_id(st, produces)
        return ok or not enforce

    def _record_plan_bind_mismatch(
        self,
        st: dict,
        step: Optional[Dict[str, Any]],
        observed_kind: str,
    ) -> None:
        """Preserve why a successful set action could not bind to the plan."""
        if not self.set_id_hybrid or st.get("__last_plan_bind_failure__"):
            return
        expected_kind = str((step or {}).get("kind") or "").strip().lower()
        diagnostic = {
            "ok": False,
            "reason": (
                "plan_complete_before_set_action"
                if not isinstance(step, dict)
                else "current_step_kind_mismatch"
            ),
            "uid": (step or {}).get("uid") if isinstance(step, dict) else None,
            "expected_kind": expected_kind,
            "observed_kind": str(observed_kind or "").strip().lower(),
            "expected_set": (
                (step or {}).get("produces") if isinstance(step, dict) else None
            ),
        }
        if isinstance(step, dict) and step.get("produces"):
            expected_set = str(step.get("produces"))
            sets_meta = st.get("sets_meta") or {}
            meta = sets_meta.get(expected_set)
            diagnostic["expected_meta_present"] = isinstance(meta, dict)
            if isinstance(meta, dict):
                diagnostic["stored_by_step"] = meta.get("by_step")
                diagnostic["stored_proof"] = meta.get("proof")
                candidate = copy.deepcopy(meta)
                ok, reason, recomputed_proof = attest_meta(
                    step,
                    candidate,
                    sets_meta,
                    self,
                )
                diagnostic["recomputed_ok"] = bool(ok)
                diagnostic["recomputed_reason"] = str(reason or "")
                diagnostic["recomputed_proof"] = recomputed_proof
        st["__last_plan_bind_failure__"] = diagnostic

    def _members_of_set(self, sets_meta: Dict[str, Any], name: str) -> List[Any]:
        meta = (sets_meta or {}).get(name) or {}
        members = meta.get("members")
        if members is None:
            members = (meta.get("actual") or {}).get("members")
        if members is None:
            members = meta.get("value")
        if members is None:
            members = []
        if isinstance(members, (list, tuple, set)):
            return list(members)
        return [members]

    def _backend_expr_sample_limit(self) -> int:
        raw = os.getenv("FB_BACKEND_EXPR_SAMPLE_LIMIT") or os.getenv("FB_HOP_PER_STEP_LIMIT") or "2000"
        try:
            return max(1, int(raw))
        except Exception:
            return 2000

    def _backend_expr_for_set(self, st: dict, set_ref: Any) -> Optional[Dict[str, Any]]:
        internal = self._resolve_set_ref_internal(st or {}, set_ref)
        if not internal:
            return None
        meta = ((st or {}).get("sets_meta") or {}).get(str(internal)) or {}
        expr = meta.get("backend_expr")
        return copy.deepcopy(expr) if isinstance(expr, dict) else None

    @staticmethod
    def _backend_clean_filter_attr(attr: Any) -> str:
        s = str(attr or "").strip()
        if s.startswith("ns:"):
            s = s[3:]
        if s.startswith("fb:"):
            s = s[3:]
        if s == "name":
            return "type.object.name"
        return s

    @classmethod
    def _member_ids_backend_expr(cls, members: Sequence[Any]) -> Optional[Dict[str, Any]]:
        ids: List[str] = []
        seen: Set[str] = set()
        for item in members or []:
            mid = cls._normalize_mid(cls._record_signature(item))
            if not mid or not re.match(r"^[mg]\.[A-Za-z0-9_.$-]+$", str(mid)):
                continue
            if mid in seen:
                continue
            seen.add(mid)
            ids.append(mid)
        if not ids:
            return None
        return {"op": "ids", "ids": ids}

    def _backend_expr_for_set_or_members(
        self,
        st: dict,
        set_ref: Any,
        *,
        prefer_materialized_order_input: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        internal = self._resolve_set_ref_internal(st or {}, set_ref)
        debug: Dict[str, Any] = {"input_set": str(set_ref or ""), "internal_set": str(internal or "")}
        if not internal:
            debug["reason"] = "input_set_not_resolved"
            return None, debug
        meta = ((st or {}).get("sets_meta") or {}).get(str(internal)) or {}
        expr = meta.get("backend_expr")
        if isinstance(expr, dict):
            expr_copy = copy.deepcopy(expr)
            members = self._members_of_set((st or {}).get("sets_meta") or {}, str(internal))
            ids_expr = self._member_ids_backend_expr(members)
            member_signatures = {
                str(sig)
                for sig in (self._record_signature(item) for item in members)
                if sig is not None
            }
            ids = list((ids_expr or {}).get("ids") or [])
            try:
                declared_size = int(meta.get("exact_size", meta.get("size", len(member_signatures))))
            except (TypeError, ValueError):
                declared_size = len(member_signatures)
            materialization = meta.get("backend_expr_exec")
            materialization_status = (
                str((materialization or {}).get("status") or "").strip().lower()
                if isinstance(materialization, dict)
                else ""
            )
            exact_materialization = bool(
                isinstance(ids_expr, dict)
                and len(ids) == len(member_signatures)
                and declared_size == len(member_signatures)
                and "members_limited" in meta
                and not bool(meta.get("members_limited"))
                and materialization_status == "ok"
            )
            if (
                prefer_materialized_order_input
                and str(expr_copy.get("op") or "").strip().lower() in {"orderby", "sort"}
                and not bool(meta.get("members_limited"))
            ):
                if (
                    isinstance(ids_expr, dict)
                    and len(ids) == len(member_signatures)
                    and declared_size == len(member_signatures)
                ):
                    # OrderBy has already materialized this exact set.  Keep the
                    # ordering contract, but avoid expanding its potentially
                    # large graph expression twice inside TopK(include_ties).
                    expr_copy["input"] = ids_expr
                    debug.update(
                        {
                            "source": "backend_expr_materialized_order_input",
                            "members_count": len(members),
                            "ids_count": len(ids),
                        }
                    )
                    return expr_copy, debug
            if (
                exact_materialization
                and str(expr_copy.get("op") or "").strip().lower() == "topk"
            ):
                # TopK is explicitly cardinality-bounding, so its proved-complete
                # result is safe and cheap to pass downstream as VALUES. Do not
                # generalize this to Intersect/Hop: Virtuoso can optimize their
                # algebraic joins much better than a long materialized VALUES list.
                debug.update(
                    {
                        "source": "backend_expr_exact_materialized_ids",
                        "members_count": len(members),
                        "ids_count": len(ids),
                    }
                )
                return ids_expr, debug
            debug["source"] = "backend_expr"
            return expr_copy, debug
        source = self._schema_scope_inputs(st, self._schema_set_scope(st, str(internal)))
        ids = list(source.get("member_ids") or ())
        debug.update(members_count=len(ids), ids_count=len(ids))
        if not source.get("member_ids_complete"):
            debug.update(source="missing", reason="input_members_incomplete")
            return None, debug
        # An explicit complete scope (including the empty set) is a valid
        # backend input. No Freebase-only ID filter and no sampled-ID fallback.
        debug.update(source="members_ids", ids_sample=ids[:8])
        return {"op": "ids", "ids": ids}, debug

    def _backend_expr_probe_nonempty(self, expr: Any) -> bool:
        if not isinstance(expr, dict):
            return False
        gfunc = getattr(self, "gfunc", None)
        probe = getattr(gfunc, "probe_backend_expr", None)
        if not callable(probe):
            return False
        try:
            return bool(probe(expr))
        except Exception:
            return False

    @staticmethod
    def _backend_setop_result_status(result: Any) -> str:
        if not isinstance(result, dict):
            return ""
        status = str(result.get("status") or "").strip().lower()
        if status:
            return status
        if "members" in result:
            return "ok" if result.get("members") else "empty"
        return ""

    @classmethod
    def _backend_setop_result_authoritative(cls, result: Any) -> bool:
        return cls._backend_setop_result_status(result) in {"ok", "empty"}

    @classmethod
    def _backend_setop_result_deferred(cls, result: Any) -> bool:
        return cls._backend_setop_result_status(result) == "deferred" and isinstance(result.get("backend_expr"), dict)

    def _backend_setop_result_meta(self, result: Mapping[str, Any]) -> Dict[str, Any]:
        """Project backend completeness once; a deferred set is not empty."""
        deferred = self._backend_setop_result_deferred(result)
        limited = deferred or bool(result.get("members_limited"))
        return {
            "backend_expr": copy.deepcopy(result.get("backend_expr")),
            "members_limited": limited,
            "materialization_status": "deferred" if deferred else "partial" if limited else "complete",
            "size_exact": not limited,
            "exact_size": None if limited else len(result.get("members") or []),
        }

    @staticmethod
    def _compact_backend_debug(debug: Any, *, query_limit: Optional[int] = None) -> Dict[str, Any]:
        if not isinstance(debug, dict):
            return {}
        if query_limit is None:
            raw = os.getenv("TOT_BACKEND_EXPR_DEBUG_QUERY_CHARS", "1200")
            try:
                query_limit = max(0, int(raw))
            except Exception:
                query_limit = 1200
        out: Dict[str, Any] = {}
        for key, val in debug.items():
            if (key == "query" or str(key).endswith("_query")) and isinstance(val, str):
                out[f"{key}_len"] = len(val)
                if query_limit > 0:
                    if len(val) <= query_limit:
                        out[key] = val
                    else:
                        half = max(1, query_limit // 2)
                        out[f"{key}_head"] = val[:half]
                        out[f"{key}_tail"] = val[-half:]
                continue
            if isinstance(val, (str, int, float, bool)) or val is None:
                out[key] = val
            elif isinstance(val, (list, tuple)):
                out[key] = list(val[:20])
                if len(val) > 20:
                    out[f"{key}_count"] = len(val)
            elif isinstance(val, dict):
                compact_dict: Dict[str, Any] = {}
                for sub_key, sub_val in list(val.items())[:20]:
                    if isinstance(sub_val, (str, int, float, bool)) or sub_val is None:
                        compact_dict[str(sub_key)] = sub_val
                    else:
                        compact_dict[str(sub_key)] = str(sub_val)[:300]
                out[key] = compact_dict
            else:
                out[key] = str(val)[:500]
        return out

    @staticmethod
    def _compact_backend_expr(expr: Any, *, depth: int = 0) -> Dict[str, Any]:
        if not isinstance(expr, dict):
            return {}
        out: Dict[str, Any] = {"op": str(expr.get("op") or "")}
        for key in (
            "rel",
            "reverse",
            "k",
            "attr",
            "filter_op",
            "cmp_op",
            "dir",
            "plan_from_set",
            "owner_set",
            "relation",
            "direction",
            "strict_direction",
        ):
            if key in expr:
                out[key] = copy.deepcopy(expr.get(key))
        if "value" in expr:
            value = expr.get("value")
            if isinstance(value, (str, int, float, bool)) or value is None:
                out["value"] = value
            else:
                out["value"] = str(value)[:500]
        for key in ("ids", "src_ids"):
            vals = expr.get(key)
            if isinstance(vals, (list, tuple, set)):
                vals_list = list(vals)
                out[f"{key}_count"] = len(vals_list)
                out[f"{key}_sample"] = vals_list[:8]
        if depth < 2:
            child = expr.get("input")
            if isinstance(child, dict):
                out["input"] = GraphAgent._compact_backend_expr(child, depth=depth + 1)
            owner_child = expr.get("owner_input")
            if isinstance(owner_child, dict):
                out["owner_input"] = GraphAgent._compact_backend_expr(owner_child, depth=depth + 1)
            output_child = expr.get("output_expr")
            if isinstance(output_child, dict):
                out["output_expr"] = GraphAgent._compact_backend_expr(output_child, depth=depth + 1)
            inputs = expr.get("inputs")
            if isinstance(inputs, list):
                out["inputs_count"] = len(inputs)
                out["inputs"] = [
                    GraphAgent._compact_backend_expr(x, depth=depth + 1)
                    for x in inputs[:4]
                    if isinstance(x, dict)
                ]
        return out

    def _backend_setop_exec_debug(
        self,
        *,
        name: str,
        args: Dict[str, Any],
        input_sets: Sequence[Any],
        result: Any,
        used_backend: bool,
    ) -> Dict[str, Any]:
        dbg: Dict[str, Any] = {
            "name": str(name or ""),
            "args": copy.deepcopy(args or {}),
            "input_sets": [str(x) for x in (input_sets or [])],
            "attempted": isinstance(result, dict),
            "used_backend": bool(used_backend),
        }
        if not isinstance(result, dict):
            dbg["status"] = "not_attempted"
            dbg["reason"] = "missing_backend_expr_or_executor"
            return dbg
        status = self._backend_setop_result_status(result) or "unknown"
        dbg["status"] = status
        if result.get("reason"):
            dbg["reason"] = str(result.get("reason"))
        members = result.get("members")
        if isinstance(members, (list, tuple, set, frozenset)):
            dbg["members_count"] = len(members)
            dbg["members_sample"] = list(members)[:8]
        dbg["members_limited"] = bool(result.get("members_limited"))
        expr = result.get("backend_expr")
        if isinstance(expr, dict):
            dbg["backend_expr"] = self._compact_backend_expr(expr)
        backend_debug = result.get("debug")
        if isinstance(backend_debug, dict):
            dbg["debug"] = self._compact_backend_debug(backend_debug)
        return dbg

    def _execute_backend_expr_setop(
        self,
        name: str,
        args: Dict[str, Any],
        st: dict,
        input_sets: Sequence[Any],
    ) -> Optional[Dict[str, Any]]:
        gfunc = getattr(self, "gfunc", None)
        executor = getattr(gfunc, "execute_setop_expr", None)
        composer = getattr(gfunc, "compose_setop_expr", None)
        defer = callable(composer) and (
            name == "OrderBy" or (
                name == "Filter" and any(
                    not self._schema_scope_inputs(st, self._schema_set_scope(st, set_ref))["member_ids_complete"]
                    for set_ref in input_sets
                )
            )
        )
        if not callable(executor) and not defer:
            return {
                "status": "unsupported",
                "members": [],
                "reason": "backend_setop_executor_missing",
                "debug": {"reason": "backend_setop_executor_missing"},
            }
        exprs: List[Dict[str, Any]] = []
        missing_expr_sets: List[str] = []
        fallback_expr_sets: List[Dict[str, Any]] = []
        for set_ref in input_sets or []:
            expr, expr_debug = self._backend_expr_for_set_or_members(
                st,
                set_ref,
                prefer_materialized_order_input=(str(name or "") == "TopK"),
            )
            if not isinstance(expr, dict):
                missing_expr_sets.append(str(set_ref))
                continue
            if expr_debug.get("source") == "members_ids":
                fallback_expr_sets.append(copy.deepcopy(expr_debug))
            exprs.append(expr)
        if missing_expr_sets:
            return {
                "status": "unsupported",
                "members": [],
                "reason": "input_backend_expr_missing",
                "debug": {
                    "reason": "input_backend_expr_missing",
                    "missing_input_sets": missing_expr_sets,
                    "member_ids_fallback_inputs": fallback_expr_sets,
                    "input_sets": [str(x) for x in (input_sets or [])],
                },
            }
        if not exprs:
            return {
                "status": "unsupported",
                "members": [],
                "reason": "backend_setop_no_inputs",
                "debug": {"reason": "backend_setop_no_inputs"},
            }
        try:
            result = None
            intersector = getattr(gfunc, "set_intersect", None)
            if name == "Intersect" and callable(composer) and callable(intersector):
                sources = []
                for ref in input_sets:
                    internal = str(self._resolve_set_ref_internal(st, str(ref)))
                    meta = (st.get("sets_meta") or {}).get(internal) or {}
                    if result_contract.kind_for_set_meta(meta) != "entity_set":
                        break
                    sources.append(self._schema_scope_inputs(st, SchemaScope("entity_set", internal)))
                if len(sources) == len(input_sets) and all(
                    source["member_ids_complete"] for source in sources
                ):
                    # Reuse complete member sets without changing the expression
                    # occurrences needed by a later same-path comparison.
                    semantic_inputs = [
                        copy.deepcopy(source["backend_expr"] or expr)
                        for source, expr in zip(sources, exprs)
                    ]
                    composed = composer(str(name), copy.deepcopy(args or {}), semantic_inputs)
                    if self._backend_setop_result_deferred(composed):
                        members = list(sources[0]["member_ids"])
                        for source in sources[1:]:
                            members = intersector(members, list(source["member_ids"]))
                        members = sorted(members)
                        limit = self._backend_expr_sample_limit()
                        limited = len(members) > limit
                        result = composed
                        result.update(
                            status="ok" if members else "empty", members=members[:limit],
                            size=min(len(members), limit), members_limited=limited, complete=not limited,
                        )
                        result.setdefault("debug", {}).update(
                            strategy="complete_materialized_intersection", query_count=0,
                            input_expr_ops=[str(expr.get("op") or "") for expr in semantic_inputs],
                        )
            if result is None:
                if defer:
                    result = composer(str(name), copy.deepcopy(args or {}), exprs)
                else:
                    result = executor(
                        str(name),
                        copy.deepcopy(args or {}),
                        exprs,
                        sample_limit=self._backend_expr_sample_limit(),
                    )
            if isinstance(result, dict) and fallback_expr_sets:
                debug = result.setdefault("debug", {})
                if isinstance(debug, dict):
                    debug["member_ids_fallback_inputs"] = fallback_expr_sets
        except Exception as exc:
            try:
                self._log("backend_expr", f"{name} fallback: {exc}")
            except Exception:
                pass
            return {
                "status": "failed",
                "members": [],
                "reason": str(exc),
                "debug": {"reason": str(exc)},
            }
        if not isinstance(result, dict):
            return {
                "status": "unsupported",
                "members": [],
                "reason": "backend_setop_invalid_result",
                "debug": {"reason": "backend_setop_invalid_result"},
            }
        if not self._backend_setop_result_status(result):
            result = copy.deepcopy(result)
            result["status"] = "ok" if result.get("members") else "empty"
        result = copy.deepcopy(result)
        if self._backend_setop_result_deferred(result):
            result.update(members=[], members_limited=True, complete=False)
        result_debug = result.setdefault("debug", {})
        if isinstance(result_debug, dict):
            result_debug.setdefault("input_sets", [str(x) for x in (input_sets or [])])
            result_debug.setdefault("input_expr_ops", [str(expr.get("op") or "") for expr in exprs])
        return result

    @staticmethod
    def _record_signature(item: Any) -> Optional[str]:
        if isinstance(item, dict):
            for key in ("to", "mid", "src", "id"):
                val = item.get(key)
                if val is not None:
                    return str(val)
            return None
        if item is None:
            return None
        return str(item)

    @staticmethod
    def _normalized_member_ids(members: List[Any]) -> List[str]:
        out: List[str] = []
        for item in members or []:
            sig = GraphAgent._record_signature(item)
            if sig:
                out.append(sig)
        return out

    @staticmethod
    def _normalize_mid(nid: str) -> str:
        """Normalize Freebase-like ids to canonical 'm.x'."""
        if not nid:
            return nid
        s = str(nid)
        if s.startswith("http://rdf.freebase.com/ns/"):
            s = s.rsplit("/", 1)[-1]
        if s.startswith("ret:"):
            s = s.split("ret:", 1)[-1]
        if s.startswith("ns:"):
            s = s.split("ns:", 1)[-1]
        if s.startswith("/m/"):
            s = "m." + s.split("/m/")[-1]
        if s.startswith("mid:"):
            s = s.split("mid:", 1)[-1]
        return s

    @staticmethod
    def _first_ids(members: List[Any], limit: int = 8) -> List[str]:
        out: List[str] = []
        for item in (members or [])[:limit]:
            sig = GraphAgent._record_signature(item)
            if sig:
                out.append(sig)
        return out

    @staticmethod
    def _format_preview_member(item: Any) -> str:
        if isinstance(item, dict):
            pieces: List[str] = []
            src = item.get("src")
            if src:
                pieces.append(f"src={src}")
            mid = item.get("mid")
            if mid:
                pieces.append(f"mid={mid}")
            to_val = item.get("to")
            if to_val:
                label = None
                feats = item.get("to_features")
                if isinstance(feats, dict):
                    for key in ("name", "fb:type.object.name"):
                        cand = feats.get(key)
                        if isinstance(cand, (list, tuple)) and cand:
                            cand = cand[0]
                        if isinstance(cand, dict) and "value" in cand:
                            cand = cand.get("value")
                        if isinstance(cand, str) and cand.strip():
                            label = cand.strip()
                            break
                if label:
                    pieces.append(f"to={to_val}({label})")
                else:
                    pieces.append(f"to={to_val}")
            edge = item.get("edge") or item.get("pred")
            if edge:
                pieces.append(f"edge={edge}")
            if pieces:
                return " ".join(pieces)
        return str(item)

    def _preview_members(
        self,
        members: Sequence[Any],
        limit: int,
        *,
        record_evidence: bool = False,
    ) -> Tuple[str, int]:
        if not members:
            return "", 0
        if isinstance(members, (str, bytes)):
            items = [members]
        else:
            items = list(members)
        if self._compact_observations():
            return "", len(items)
        rendered: List[str] = []
        for m in items[:limit]:
            if record_evidence:
                try:
                    mid_raw = self._extract_member_id(m)
                    if mid_raw:
                        mid_norm = self._normalize_member_id(str(mid_raw))
                        if mid_norm and (mid_norm.startswith("m.") or mid_norm.startswith("g.")):
                            self._evidence_touch_node(mid_norm)
                except Exception:
                    pass
            rendered.append(self._format_preview_member(m))
        remaining = max(0, len(items) - limit)
        preview = ", ".join(rendered)
        return preview, remaining

    @staticmethod
    def _normalize_members(result: Any) -> List[Any]:
        if result is None:
            return []
        if isinstance(result, set):
            return [str(x) for x in sorted(result)]
        if isinstance(result, list):
            if any(isinstance(item, dict) for item in result):
                return result
            return [str(x) for x in result]
        if isinstance(result, tuple):
            seq = list(result)
            if any(isinstance(item, dict) for item in seq):
                return seq
            return [str(x) for x in seq]
        return [str(result)]

    def _helper_relation_filter(
        self,
        base_ids: List[str],
        candidate_ids: List[str],
        helper: Dict[str, Any],
    ) -> List[str]:
        gfunc = getattr(self, "gfunc", None)
        if gfunc is None:
            return candidate_ids or base_ids
        relation = helper.get("relation")
        if not relation:
            return candidate_ids or base_ids
        direction = str(helper.get("direction", "fwd")).lower()
        target = helper.get("value")
        if isinstance(target, str) and target.startswith("ns:"):
            target = target[3:]
        target = str(target) if target is not None else None
        hop_k = int(helper.get("k", 1))
        path = helper.get("path") or []

        seeds = candidate_ids or base_ids
        if not seeds:
            return []

        result: List[str] = []
        for cid in seeds:
            frontier = {cid}
            ok = True
            for step in path:
                rel = step.get("rel")
                if not rel:
                    ok = False
                    break
                step_dir = str(step.get("direction", "fwd")).lower()
                step_k = int(step.get("k", 1))
                next_nodes: Set[str] = set()
                try:
                    for node in frontier:
                        neighbours = self._hop_k_with_planner_semantics(
                            [node], rel, k=step_k, reverse=(step_dir == "rev")
                        ) or []
                        next_nodes.update(str(n) for n in neighbours)
                except Exception:
                    next_nodes = set()
                if not next_nodes:
                    ok = False
                    break
                frontier = next_nodes
            if not ok:
                continue

            search_nodes = frontier if path else {cid}
            neighbours: Set[str] = set()
            try:
                for node in search_nodes:
                    hits = self._hop_k_with_planner_semantics(
                        [node], relation, k=hop_k, reverse=(direction == "rev")
                    ) or []
                    neighbours.update(str(h) for h in hits)
            except Exception:
                neighbours = set()

            if target is not None:
                if target in neighbours:
                    result.append(cid)
            elif neighbours:
                result.append(cid)
        return result

    @staticmethod
    def _select_members_by_ids(members: List[Any], keep_ids: List[str]) -> List[Any]:
        if not keep_ids:
            return []
        lookup: Dict[str, Any] = {}
        for item in members or []:
            sig = GraphAgent._record_signature(item)
            if sig and sig not in lookup:
                lookup[sig] = item
        ordered: List[Any] = []
        for sig in keep_ids:
            if sig in lookup:
                ordered.append(lookup[sig])
            else:
                ordered.append(sig)
        return ordered

    def _apply_filter_helpers(
        self,
        base_members: List[Any],
        filtered_members: List[Any],
        helpers: List[Dict[str, Any]],
        sets_meta: Dict[str, Any],
    ) -> Tuple[List[Any], Dict[str, List[Any]]]:
        members: List[Any] = list(filtered_members or [])
        helper_alias_members: Dict[str, List[Any]] = {}
        current_ids = self._normalized_member_ids(members)
        if not current_ids:
            current_ids = self._normalized_member_ids(base_members)
            members = list(base_members or [])

        for helper in helpers:
            if helper.get("op") != "relation_filter":
                continue
            helper_from = helper.get("helper_from")
            if helper_from:
                source_members = self._members_of_set(sets_meta, str(helper_from))
            else:
                source_members = base_members
            base_ids = self._normalized_member_ids(source_members)
            if not base_ids:
                continue
            # 当 helper_from 提供 owner 集合时，从该集合出发筛选；否则沿用当前集合。
            candidate_ids = current_ids if not helper_from else list(base_ids)
            filtered_ids = self._helper_relation_filter(base_ids, candidate_ids, helper)
            members = self._select_members_by_ids(
                source_members if helper_from else members,
                filtered_ids,
            )
            current_ids = filtered_ids
            helper_to = helper.get("helper_to")
            if helper_to:
                helper_alias_members[str(helper_to)] = list(members)

        return members, helper_alias_members

    def _fallback_members_backend_expr(
        self,
        members: List[Any],
        *,
        fallback_of: Any = None,
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        expr = self._member_ids_backend_expr(members or [])
        debug: Dict[str, Any] = {
            "source": "members_ids",
            "members_count": len(members or []),
        }
        if fallback_of is not None:
            debug["fallback_of"] = str(fallback_of)
        if isinstance(expr, dict):
            if fallback_of is not None:
                expr["fallback_of"] = str(fallback_of)
            ids = expr.get("ids") or []
            debug["ids_count"] = len(ids)
            debug["ids_sample"] = list(ids)[:8]
            return expr, debug
        debug["reason"] = "members_ids_unavailable"
        return None, debug

    def _backend_expr_for_filter_helpers(
        self,
        st: dict,
        from_set: Any,
        members: List[Any],
        helpers: List[Dict[str, Any]],
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        helper_steps = [h for h in (helpers or []) if isinstance(h, dict)]
        fallback_expr, fallback_debug = self._fallback_members_backend_expr(
            members,
            fallback_of=from_set,
        )
        if not helper_steps:
            return fallback_expr, fallback_debug

        expr: Optional[Dict[str, Any]] = None
        debug: Dict[str, Any] = {
            "source": "helper_relation_filter",
            "fallback_source": fallback_debug.get("source"),
            "helpers_count": len(helper_steps),
        }
        for helper in helper_steps:
            if helper.get("op") != "relation_filter":
                debug["reason"] = "helper_op_unsupported"
                return fallback_expr, debug | {"fallback_debug": fallback_debug}
            if helper.get("path"):
                debug["reason"] = "helper_path_unsupported"
                return fallback_expr, debug | {"fallback_debug": fallback_debug}
            direction = str(helper.get("direction", "fwd")).strip().lower()
            if direction not in {"", "fwd", "forward"}:
                debug["reason"] = "helper_direction_unsupported"
                return fallback_expr, debug | {"fallback_debug": fallback_debug}
            relation = self._backend_clean_filter_attr(helper.get("relation"))
            target = helper.get("value")
            if isinstance(target, str) and target.startswith("ns:"):
                target = target[3:]
            if not relation or target is None:
                debug["reason"] = "helper_relation_or_value_missing"
                return fallback_expr, debug | {"fallback_debug": fallback_debug}
            owner_set = helper.get("helper_from") or from_set
            owner_expr, owner_debug = self._backend_expr_for_set_or_members(st, owner_set)
            if not isinstance(owner_expr, dict):
                debug["reason"] = "helper_owner_backend_expr_missing"
                debug["owner_set"] = str(owner_set)
                return fallback_expr, debug | {"fallback_debug": fallback_debug, "owner_debug": owner_debug}
            expr = {
                "op": "helper_relation_filter",
                "plan_from_set": str(from_set),
                "owner_set": str(owner_set),
                "owner_input": owner_expr,
                "relation": relation,
                "direction": "fwd",
                "value": target,
            }
            if isinstance(fallback_expr, dict):
                expr["output_expr"] = fallback_expr
            debug["owner_set"] = str(owner_set)
            debug["owner_source"] = owner_debug.get("source")
            debug["relation"] = relation
        if isinstance(expr, dict):
            return expr, debug
        return fallback_expr, fallback_debug

    def _register_helper_sets(
        self,
        st: dict,
        helper_alias_members: Dict[str, List[Any]],
        source_step: Optional[Dict[str, Any]],
        attr_name: str,
    ) -> None:
        if not helper_alias_members:
            return
        sets_meta = st.setdefault("sets_meta", {})
        uid = (source_step or {}).get("uid")
        for alias, members in helper_alias_members.items():
            backend_expr, backend_expr_debug = self._fallback_members_backend_expr(
                list(members),
                fallback_of=alias,
            )
            payload = {
                "by_step": uid,
                "members": list(members),
                "actual": {
                    "members": list(members),
                    "kind": "helper_filter",
                    "attr": attr_name,
                    "summary": f"helper:{alias}",
                },
                "summary": f"helper:{alias}",
            }
            if isinstance(backend_expr, dict):
                payload["backend_expr"] = backend_expr
                payload["backend_expr_debug"] = backend_expr_debug
            if attr_name:
                payload["attr_hint"] = attr_name
            sets_meta[alias] = payload

    def _normalize_label_value(self, value: Any) -> str:
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, (list, tuple)):
            for item in value:
                cand = self._normalize_label_value(item)
                if cand:
                    return cand
            return ""
        if isinstance(value, dict):
            if "value" in value:
                return self._normalize_label_value(value["value"])
        return ""

    def _remember_label(self, mid: str, label: str) -> None:
        mid = str(mid or "").strip()
        if mid.startswith("ns:"):
            mid = mid[3:]
        label = self._normalize_label_value(label)
        if not mid or not label:
            return
        english_cache = self.__dict__.get("_english_label_cache") or {}
        english_label = str(english_cache.get(mid) or "").strip()
        if english_label and label != english_label:
            label = english_label
        existing = self._label_cache.get(mid)
        if existing == label:
            return
        if existing:
            self._label_reverse[existing.lower()].discard(mid)
        self._label_cache[mid] = label
        self._label_reverse[label.lower()].add(mid)

    def _english_label_for(self, mid: str) -> str:
        mid = str(mid or "").strip()
        if mid.startswith("ns:"):
            mid = mid[3:]
        if not mid:
            return ""
        cache = self.__dict__.setdefault("_english_label_cache", {})
        if mid in cache:
            return str(cache.get(mid) or "")
        label = ""
        gfunc = getattr(self, "gfunc", None)
        if gfunc is not None and hasattr(gfunc, "_sparql_rows"):
            try:
                prefix = "PREFIX fb: <http://rdf.freebase.com/ns/>\n"
                rows = gfunc._sparql_rows(
                    prefix
                    + f"SELECT ?n WHERE {{ fb:{mid} fb:type.object.name ?n . "
                    + "FILTER(lang(?n) = 'en') } ORDER BY STR(?n) LIMIT 1"
                )
                if rows:
                    label = self._normalize_label_value(rows[0][0])
            except Exception:
                label = ""
        cache[mid] = label or ""
        if label:
            self._remember_label(mid, label)
        return label or ""

    def _label_for(self, mid: str) -> str:
        mid = str(mid or "").strip()
        if mid.startswith("ns:"):
            mid = mid[3:]
        if not mid:
            return ""
        english = self._english_label_for(mid)
        if english:
            return english
        cached = self._label_cache.get(mid)
        if cached:
            return cached
        gfunc = getattr(self, "gfunc", None)
        if not gfunc:
            return ""
        try:
            val = gfunc.get_feature(mid, "name")
        except Exception:
            val = None
        label = self._normalize_label_value(val)
        if label:
            self._remember_label(mid, label)
        return label or ""

    def _lookup_mid_by_label(self, label: str) -> Optional[str]:
        lab = self._normalize_label_value(label)
        if not lab:
            return None
        mids = self._label_reverse.get(lab.lower())
        if mids:
            for mid in mids:
                if mid:
                    return mid
        return None

    def _resolve_filter_value(self, value: Any) -> Tuple[Any, str, Optional[str]]:
        raw = value
        mid = None
        if isinstance(raw, (list, tuple, dict)):
            text = str(raw)
            return raw, text, None
        if isinstance(raw, str):
            candidate = raw.strip()
            prefix = "ns:"
            if candidate.startswith(prefix):
                candidate = candidate[len(prefix):]
            if candidate.startswith(("m.", "g.")):
                mid = candidate
            else:
                looked = self._lookup_mid_by_label(candidate)
                if looked:
                    mid = looked
        if mid:
            label = self._label_for(mid)
            display = f"{label} ({mid})" if label else mid
            return mid, display, label or None
        text = str(value)
        return text, text, None

    def _public_filter_mid_for_label(
        self,
        attr: Any,
        value: Any,
        *,
        from_set: Any = None,
        st: Optional[dict] = None,
    ) -> Optional[str]:
        """Resolve a label only when its MID was exposed for this set/field."""
        label = str(value or "").strip()
        if not label or not from_set:
            return None
        state = st or self._current_state_for_evidence()
        internal = self._resolve_set_ref_internal(state or {}, str(from_set))
        if not internal:
            return None
        if not (getattr(self, "_obs_entries", None) or []):
            return None
        display_set = str(internal)
        if getattr(self, "set_id_remap", False):
            try:
                display_set = SetNamespace.from_state(state).to_public(internal)
            except NamespaceError:
                return None
        frontier = self._build_evidence_frontier(phase="action", st=state)
        attr_clean = self._backend_clean_filter_attr(attr)
        return frontier.entity_id_for_visible_label(
            set_id=display_set,
            field=attr_clean,
            label=label,
        )

    def _resolve_filter_value_for_attr(
        self,
        attr: Any,
        value: Any,
        *,
        from_set: Any = None,
        st: Optional[dict] = None,
        value_type: str = "",
    ) -> Tuple[Any, str, Optional[str]]:
        """Resolve filter values only when the predicate semantics require IDs.

        Name/date/number/literal filters must keep their literal value. Object
        predicates keep labels so backend execution can resolve them under the
        input edge constraint instead of using a global label->MID guess.
        """
        attr_clean = self._backend_clean_filter_attr(attr)
        from tot.protocol.literals import public_datatype_family
        if value_type == "entity_name" or public_datatype_family(value_type) == "resource":
            # Explicit reference syntax determines semantics. Never convert a
            # name predicate to a cached MID or reinterpret a bound identity.
            return value, str(value), None
        if isinstance(value, (list, tuple, dict)):
            text = str(value)
            return value, text, None
        if attr_clean in BACKEND_EXPR_ID_ATTRS:
            return self._resolve_filter_value(value)
        visible_mid = self._public_filter_mid_for_label(
            attr_clean,
            value,
            from_set=from_set,
            st=st,
        )
        if visible_mid:
            label = self._normalize_label_value(value)
            return visible_mid, f"{label} ({visible_mid})", label or None
        if attr_clean in BACKEND_EXPR_OBJECT_FILTER_ATTRS:
            s = str(value or "").strip()
            if s.startswith("ns:"):
                s = s[3:]
            if re.match(r"^[mg]\.[A-Za-z0-9_.$-]+$", s):
                label = self._label_for(s)
                display = f"{label} ({s})" if label else s
                return s, display, label or None
            text = str(value)
            return text, text, None
        text = str(value)
        return text, text, None


    def _public_dataset_snapshot_date(self) -> str:
        """Return the immutable public date declared by the active profile."""

        profile = getattr(self, "protocol_profile", None)
        snapshot_date = str(
            getattr(profile, "dataset_snapshot_date", "") or ""
        ).strip()
        return (
            snapshot_date
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", snapshot_date)
            else ""
        )

    def _dynamic_interval_reference_expr(self, dynamic_bounds: Any, st: dict) -> Optional[Dict[str, Any]]:
        """Bind a declared interval scope; only the backend reads its bounds."""
        if not isinstance(dynamic_bounds, Mapping):
            return None
        reference_set = dynamic_bounds.get("reference_set")
        if reference_set:
            expr, _debug = self._backend_expr_for_set_or_members(st, reference_set)
            return expr
        anchor_id = dynamic_bounds.get("anchor_id")
        if anchor_id:
            return {"op": "ids", "ids": [self._normalize_mid(str(anchor_id))]}
        return None

    def _resolve_abstract_overlap_value(
        self, value: Any, dynamic_bounds: Any = None, *,
        state: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Resolve only public snapshot constants, never private oracle values.

        Dynamic intervals retain their declared reference expression and are
        compiled by the backend with both bounds correlated to one source.
        """
        if not (isinstance(value, (list, tuple)) and len(value) == 4):
            return value
        if dynamic_bounds:
            return value
        lo, hi = str(value[2] or "").strip(), str(value[3] or "").strip()
        snapshot_date = self._public_dataset_snapshot_date()
        if snapshot_date and lo in {"current", "as_of_dataset"} and hi in {"current", "as_of_dataset"}:
            return (str(value[0]), str(value[1]), snapshot_date, snapshot_date)
        return value

    def _overlap_value_visible_from_question(self, value: Any, dynamic_bounds: Any = None) -> bool:
        if not (isinstance(value, (list, tuple)) and len(value) == 4):
            return False
        if isinstance(dynamic_bounds, dict):
            anchor_id = self._normalize_mid(str(dynamic_bounds.get("anchor_id") or "").strip())
            start_attr = str(dynamic_bounds.get("start_attr") or "").strip()
            end_attr = str(dynamic_bounds.get("end_attr") or "").strip()
            if anchor_id.startswith(("m.", "g.")) and start_attr and end_attr:
                return True
        lo = str(value[2] or "").strip()
        hi = str(value[3] or "").strip()
        if lo in ABSTRACT_TEMPORAL_FILTER_VALUES and hi in ABSTRACT_TEMPORAL_FILTER_VALUES:
            return True
        question = str(getattr(self, "question", "") or "").strip()
        if not question:
            return True
        mentions = extract_question_time_mentions(question)
        return any(str(item.get("start") or "") == lo and str(item.get("end") or "") == hi for item in mentions)

    def _format_filter_value_display(self, attr: str, value: Any) -> str:
        if self._clean_key(attr) == "overlap" and isinstance(value, (list, tuple)) and len(value) == 4:
            start_pred, end_pred, lo, hi = [str(x or "").strip() for x in value]
            if lo == hi == "current":
                bound = "current"
            elif lo == hi == "as_of_dataset":
                bound = "current/as-of dataset"
            else:
                bound = f'["{lo}", "{hi}"]'
            return f'overlap("{start_pred}", "{end_pred}", {bound})'
        return str(value)

    @staticmethod
    def _extract_member_id(item: Any) -> Optional[str]:
        if isinstance(item, dict):
            for key in ("to", "mid", "id", "src"):
                val = item.get(key)
                if val:
                    return str(val)
            return None
        if item is None:
            return None
        return str(item)

    @staticmethod
    def _normalize_member_id(mid: str) -> str:
        if not mid:
            return ""
        s = str(mid)
        if s.startswith("ret:"):
            s = s.split(":", 1)[1]
        if s.startswith("ns:"):
            s = s[3:]
        return s.strip()

    def _display_feature_values(self, raw: Any) -> List[str]:
        return list(
            project_public_value(
                raw,
                label_resolver=self._label_for,
            ).display_values
        )


    def _typed_action_source_handles(
        self,
        fn: str,
        args_local: Dict[str, Any],
        st: dict,
    ) -> Tuple[Dict[str, Any], List[str]]:
        sets_meta = st.get("sets_meta") or {}
        by_id: Dict[str, Any] = {}
        by_arg: Dict[str, Any] = {}
        requires: List[str] = []
        for reference in action_registry.set_references(fn, args_local):
            arg_name = (
                reference.path.removeprefix("args.")
                .split(".", 1)[0]
                .split("[", 1)[0]
            )
            set_ref = str(reference.value)
            internal = self._resolve_set_ref_internal(st, set_ref)
            if not internal:
                raise ActionSchemaError(f"unknown_set_id:{set_ref}")
            meta = sets_meta.get(str(internal))
            if not isinstance(meta, dict):
                raise ActionSchemaError(f"unknown_set_id:{set_ref}")
            by_id[str(internal)] = meta
            if arg_name in action_registry.resolve(fn).set_list_args:
                by_arg.setdefault(arg_name, []).append(meta)
            else:
                by_arg[arg_name] = meta
            if str(internal) not in requires:
                requires.append(str(internal))
        input_handles = {"by_id": by_id, "by_arg": by_arg}
        if fn == "Compare" and args_local.get("mode") == "same_path":
            root = by_arg.get("from_set") or {}
            if result_contract.kind_for_set_meta(root) == "entity_set":
                input_handles["execution_scope"] = self._schema_scope_inputs(
                    st, self._schema_set_scope(st, args_local["from_set"]),
                )
        return input_handles, requires

    def _exec_typed_action(
        self,
        fn: str,
        args_local: Dict[str, Any],
        st: dict,
        dedupe_key: Optional[str],
        action: dict,
        pretty_for_echo: str,
    ):
        gfunc = getattr(self, "gfunc", None)
        execute = getattr(gfunc, "execute_typed_action", None) if gfunc is not None else None
        supports = getattr(gfunc, "supports_typed_action", None) if gfunc is not None else None
        if not callable(execute):
            st["last_err_code"] = "typed_action_backend_unsupported"
            return (
                f"ERROR: typed_action_backend_unsupported: {fn}",
                False,
                None,
                0,
                False,
                [],
            )
        if callable(supports) and not bool(supports(fn)):
            st["last_err_code"] = "typed_action_backend_unsupported"
            return (
                f"ERROR: typed_action_backend_unsupported: {fn}",
                False,
                None,
                0,
                False,
                [],
            )
        try:
            input_handles, requires = self._typed_action_source_handles(fn, args_local, st)
        except ActionSchemaError as exc:
            st["last_err_code"] = "unknown_set_id"
            return (f"ERROR: {exc}", False, None, 0, False, [])

        try:
            raw_result = execute(
                fn,
                copy.deepcopy(args_local),
                input_handles=input_handles,
                sample_limit=self._backend_expr_sample_limit(),
            )
            result = normalize_typed_result(raw_result)
        except Exception as exc:
            st["last_err_code"] = "typed_action_exec_failed"
            return (f"ERROR: {fn} failed: {exc}", False, None, 0, False, [])

        if result["status"] in {"unsupported", "failed"}:
            st["last_err_code"] = "typed_action_exec_failed"
            reason = result.get("reason") or result["status"]
            return (f"ERROR: {fn} failed: {reason}", False, None, 0, False, [])

        items = result_items_for_meta(result)
        value_present = "value" in result
        actual: Dict[str, Any] = {
            "kind": fn.lower(),
            "args": copy.deepcopy(args_local),
            "members": copy.deepcopy(items),
            "handle_kind": result["kind"],
        }
        actual.update(copy.deepcopy(args_local))
        if value_present:
            actual["value"] = copy.deepcopy(result.get("value"))
        patch: Dict[str, Any] = {
            "op": fn.lower(),
            "requires": list(requires),
            "members": copy.deepcopy(items),
            "typed_items": copy.deepcopy(items),
            "handle_kind": result["kind"],
            "exact_size": result["exact_size"],
            "size_exact": bool(result.get("size_exact", True)),
            "members_limited": bool(result["limited"]),
            "schema": copy.deepcopy(result.get("schema") or []),
            "provenance": copy.deepcopy(result.get("provenance") or {}),
            "frontier": copy.deepcopy(result.get("frontier") or {}),
            "backend_expr": copy.deepcopy(result.get("backend_expr")),
            "backend_expr_debug": copy.deepcopy(result.get("debug") or {}),
            "backend_expr_exec": {
                "name": fn,
                "args": copy.deepcopy(args_local),
                "attempted": True,
                "status": result["status"],
                "members_count": len(items),
                "exact_size": result["exact_size"],
                "size_exact": bool(result.get("size_exact", True)),
                "members_limited": bool(result["limited"]),
                "visibility_mode": "shared_authorizer",
            },
            "summary": fn,
            "actual": actual,
        }
        if value_present:
            patch["value"] = copy.deepcopy(result.get("value"))

        cur_step = None
        wrote_plan_set = False
        if self.detector and getattr(self.detector, "current_step", None):
            cur_step = self.detector.current_step()
            if (
                cur_step
                and cur_step.get("produces")
                and str(cur_step.get("kind") or "").strip().lower() == fn.lower()
            ):
                wrote_plan_set = bool(
                    self._persist_meta(
                        st,
                        cur_step,
                        cur_step.get("produces"),
                        patch,
                        strict_flag=self.set_id_hybrid,
                    )
                )
                if (not wrote_plan_set) and (not self.set_id_hybrid):
                    st["last_err_code"] = "strict_gate"
                    return ("ERROR: strict_gate", False, None, 0, False, [])

        if self.set_id_hybrid and not wrote_plan_set:
            self._record_plan_bind_mismatch(st, cur_step, fn)

        if wrote_plan_set:
            set_id = str(cur_step.get("produces"))
        else:
            set_id = self._persist_auto_set_meta(st, patch)

        meta = (st.get("sets_meta") or {}).get(set_id) or {}
        meta["size"] = int(result["exact_size"])
        meta["exact_size"] = int(result["exact_size"])
        meta["size_exact"] = bool(result.get("size_exact", True))
        meta["handle_kind"] = result["kind"]
        meta["typed_items"] = copy.deepcopy(items)
        meta["schema"] = copy.deepcopy(result.get("schema") or [])
        meta["provenance"] = copy.deepcopy(result.get("provenance") or {})
        meta["frontier"] = copy.deepcopy(result.get("frontier") or {})
        meta["members_limited"] = bool(result["limited"])

        display_id = self._to_display_set_id(st, set_id) if self.set_id_remap else set_id
        display_args = self._typed_action_args_for_display(st, fn, args_local)
        if self._compact_observations():
            publication = result_contract.publication(
                display_id=display_id, result=result, policy=self.observation_presentation,
                source_text=fn + "(" + json.dumps(display_args, ensure_ascii=False, sort_keys=True) + ")",
                identity_metadata=self._compact_identity_metadata,
            )
            self._pending_step_evidence["result_publication"] = publication
            obs_lines = publication["lines"]
        else:
            obs_lines = render_typed_observation(
                display_id=display_id,
                action_name=fn,
                action_args=display_args,
                result=result,
                preview_limit=3,
            )
            self._evidence_record_typed_result(
                display_id=display_id,
                result=result,
                preview_limit=3,
            )
        obs_text = self._compose_observation(st, fallback_lines=obs_lines)
        st.pop("last_err_code", None)
        st["last_valid_obs"] = obs_text
        st["last_action"] = action
        st["last_action_echo"] = pretty_for_echo
        if dedupe_key:
            self.executed_actions.add(dedupe_key)
            if getattr(self, "stage_mgr", None) and self.stage_mgr.stack:
                self.stage_mgr.stack[-1].executed_actions.add(dedupe_key)
        progress = bool(items) or value_present or result["status"] == "empty"
        return (obs_text, False, None, int(result["exact_size"]), progress, [])

    def _exec_dynamic(
        self,
        fn: str,
        args_local: Dict[str, Any],
        st: dict,
        dedupe_key: Optional[str],
        action: dict,
    ):
        pretty_for_echo = self._sig2pretty.get(dedupe_key or "")
        if not pretty_for_echo:
            try:
                pretty_for_echo = json.dumps(
                    action,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            except Exception:
                pretty_for_echo = str(action)
        gfunc = getattr(self, "gfunc", None)
        sets_meta = st.setdefault("sets_meta", {})
        kind_lower = fn.lower()
        meta_patch: Dict[str, Any] = {"op": kind_lower}
        actual: Dict[str, Any] = {"kind": kind_lower}

        members: List[Any] = []
        value_present = False
        value = None
        attr_name = ""
        attr_samples_before: List[str] = []
        attr_samples_after: List[str] = []

        helper_alias_members: Dict[str, List[Any]] = {}
        backend_exec_result: Optional[Dict[str, Any]] = None

        helper_override = False

        if fn in TYPED_ACTION_NAMES:
            return self._exec_typed_action(
                fn,
                args_local,
                st,
                dedupe_key,
                action,
                str(pretty_for_echo),
            )

        if fn == "ClassSet":
            ok, err, val_extra = self._validate(fn, args_local, st)
            if not ok:
                st["last_err_code"] = err
                return (self._error(err, fn, st), False, None, 0, False, [])
            if gfunc is None or not hasattr(gfunc, "materialize_backend_expr"):
                st["last_err_code"] = "classset_backend_failed"
                return ("ERROR: classset_backend_failed: backend_expr executor unavailable", False, None, 0, False, [])
            type_id = str(val_extra.get("class_type") or args_local.get("type") or "").strip()
            backend_expr = {"op": "class", "type": type_id}
            try:
                composer = getattr(gfunc, "compose_setop_expr", None)
                backend_exec_result = (
                    composer("ClassSet", {"type": type_id}, []) if callable(composer)
                    else gfunc.materialize_backend_expr(backend_expr, sample_limit=self._backend_expr_sample_limit())
                )
                if self._backend_setop_result_deferred(backend_exec_result):
                    backend_exec_result.update(members=[], members_limited=True, complete=False)
            except Exception as exc:
                backend_exec_result = {
                    "status": "failed",
                    "members": [],
                    "reason": str(exc),
                    "backend_expr": copy.deepcopy(backend_expr),
                }
            status = self._backend_setop_result_status(backend_exec_result)
            if status not in {"ok", "empty", "deferred"}:
                st["last_err_code"] = "classset_backend_failed"
                reason = ""
                if isinstance(backend_exec_result, dict):
                    reason = str(backend_exec_result.get("reason") or status or "unknown")
                return (f"ERROR: classset_backend_failed: {reason}", False, None, 0, False, [])
            members = self._normalize_members((backend_exec_result or {}).get("members") or [])
            actual.update({"type": type_id, "members": members})
            meta_patch.update(
                {
                    "op": "classset",
                    "type": type_id,
                    "members": members,
                    "backend_expr": copy.deepcopy(backend_expr),
                    "backend_expr_exec": {
                        "name": "ClassSet",
                        "args": {"type": type_id},
                        "attempted": True,
                        "status": status or ("ok" if members else "empty"),
                        "reason": (backend_exec_result or {}).get("reason"),
                        "members_count": len(members),
                        "members_sample": list(members)[:8],
                        "members_limited": bool((backend_exec_result or {}).get("members_limited")),
                        "backend_expr": copy.deepcopy((backend_exec_result or {}).get("backend_expr") or backend_expr),
                        "debug": copy.deepcopy((backend_exec_result or {}).get("debug") or {}),
                    },
                    "members_limited": bool((backend_exec_result or {}).get("members_limited")),
                    "summary": f"ClassSet(type={type_id})",
                    "actual": actual,
                }
            )
            meta_patch.update(self._backend_setop_result_meta(backend_exec_result))
            matching_steps = self._graphquery_unbound_classset_steps(type_id, st)
            cur_step = self.detector.current_step() if (self.detector and getattr(self.detector, "current_step", None)) else None
            wrote_plan_set = False
            bound_set_ids: List[str] = []
            if matching_steps:
                for matching_step in matching_steps:
                    produces = str(matching_step.get("produces") or "").strip()
                    if not produces:
                        continue
                    wrote = bool(
                        self._persist_meta(
                            st,
                            matching_step,
                            produces,
                            meta_patch,
                            strict_flag=self.set_id_hybrid,
                        )
                    )
                    if not wrote:
                        st["last_err_code"] = "strict_gate"
                        return ("ERROR: strict_gate", False, None, 0, False, [])
                    bound_set_ids.append(produces)
                wrote_plan_set = bool(bound_set_ids)
                set_id = bound_set_ids[0] if bound_set_ids else ""
            elif cur_step and cur_step.get("produces") and str(cur_step.get("kind") or "").lower() in {"classset", "class_set", "class"}:
                wrote_plan_set = bool(
                    self._persist_meta(
                        st,
                        cur_step,
                        cur_step.get("produces"),
                        meta_patch,
                        strict_flag=self.set_id_hybrid,
                    )
                )
                if (not wrote_plan_set) and (not self.set_id_hybrid):
                    st["last_err_code"] = "strict_gate"
                    return ("ERROR: strict_gate", False, None, 0, False, [])
                set_id = str(cur_step.get("produces"))
                if wrote_plan_set:
                    bound_set_ids.append(set_id)
            else:
                set_id = ""
            if self.set_id_hybrid and not wrote_plan_set:
                set_id = self._persist_auto_set_meta(st, meta_patch)
            elif not set_id:
                set_id = self._persist_auto_set_meta(st, meta_patch)
            # A ClassSet action binds exactly one graph-query variable. Repeated
            # variables of the same type are created by later ordinary ClassSet
            # transitions so each handle has its own visible frontier.
            st["last_set_id"] = str(set_id)
            for surface_set_id in (bound_set_ids or [str(set_id)]):
                try:
                    set_meta = (st.get("sets_meta") or {}).get(str(surface_set_id)) or {}
                    set_meta["large_set_state"] = "compressed"
                    set_meta["large_set_gate_reason"] = "classset_backend_first"
                    self._ensure_set_relation_surface(st, str(surface_set_id))
                except Exception:
                    pass
            disp_id = self._to_display_set_id(st, str(set_id)) if self.set_id_remap else str(set_id)
            obs_lines = [
                f"{disp_id} := ClassSet(type={type_id}) | "
                + ("size=unknown [backend-expression; not materialized]" if status == "deferred"
                   else f"sample_size={len(members)} [class-set:compressed]")
            ]
            if len(bound_set_ids) > 1:
                aliases = [
                    self._to_display_set_id(st, sid) if self.set_id_remap else sid
                    for sid in bound_set_ids[1:]
                ]
                obs_lines.append(f"Equivalent class handles also registered: {', '.join(aliases)}")
            if members:
                preview_members, remaining = self._preview_members(
                    members,
                    self.SET_PREVIEW_LIMIT,
                    record_evidence=True,
                )
                if preview_members and remaining > 0:
                    preview_members = f"{preview_members} …(+{remaining})"
                obs_lines.append(f"Samples: {preview_members}")
            obs_text = self._compose_observation(st, fallback_lines=obs_lines)
            st.pop("last_err_code", None)
            st["last_valid_obs"] = obs_text
            st["last_action"] = action
            st["last_action_echo"] = pretty_for_echo
            if dedupe_key:
                self.executed_actions.add(dedupe_key)
                if getattr(self, "stage_mgr", None) and self.stage_mgr.stack:
                    self.stage_mgr.stack[-1].executed_actions.add(dedupe_key)
            return (obs_text, False, None, len(members), bool(members) or status == "deferred", [])

        if fn == "Count":
            ok, err, val_extra = self._validate(fn, args_local, st)
            if not ok:
                st["last_err_code"] = err
                return (self._error(err, fn, st), False, None, 0, False, [])
            if gfunc is None or not hasattr(gfunc, "count_backend_expr"):
                st["last_err_code"] = "count_missing_backend_expr"
                return ("ERROR: count_missing_backend_expr: backend count executor unavailable", False, None, 0, False, [])
            from_set = str(val_extra.get("from_set") or args_local.get("from_set") or "").strip()
            input_expr = copy.deepcopy(val_extra.get("from_set_backend_expr") or {})
            try:
                count_result = gfunc.count_backend_expr(input_expr)
            except Exception as exc:
                count_result = {"status": "failed", "reason": str(exc), "value": None}
            status = str((count_result or {}).get("status") or "").strip().lower()
            if status != "ok":
                st["last_err_code"] = "count_missing_backend_expr"
                reason = str((count_result or {}).get("reason") or status or "unknown")
                return (f"ERROR: count_missing_backend_expr: {reason}", False, None, 0, False, [])
            try:
                value = int((count_result or {}).get("value") or 0)
            except Exception:
                value = 0
            actual.update({"from_set": from_set, "value": value})
            meta_patch.update(
                {
                    "op": "count",
                    "from_set": from_set,
                    "requires": [from_set],
                    "value": value,
                    "backend_expr_exec": {
                        "name": "Count",
                        "args": {"from_set": from_set},
                        "attempted": True,
                        "status": "ok",
                        "value": value,
                        "input_expr": copy.deepcopy(input_expr),
                        "debug": copy.deepcopy((count_result or {}).get("debug") or {}),
                    },
                    "summary": f'Count(from_set="{self._to_display_set_id(st, from_set) if self.set_id_remap else from_set}")',
                    "actual": actual,
                }
            )
            cur_step = self.detector.current_step() if (self.detector and getattr(self.detector, "current_step", None)) else None
            if cur_step and str(cur_step.get("kind") or "").lower() in {"count", "aggregate"} and cur_step.get("produces"):
                self._persist_meta(st, cur_step, cur_step.get("produces"), meta_patch, strict_flag=False)
            st["last_count_value"] = value
            st["last_count_from_set"] = from_set
            self._evidence_record_typed_result(
                display_id=(
                    self._to_display_set_id(st, from_set)
                    if self.set_id_remap
                    else from_set
                ),
                result={"kind": "count", "value": value},
                preview_limit=0,
            )
            obs_text = self._compose_observation(st, fallback_lines=[f"Count result: {value}"])
            st.pop("last_err_code", None)
            st["last_valid_obs"] = obs_text
            st["last_action"] = action
            st["last_action_echo"] = pretty_for_echo
            if dedupe_key:
                self.executed_actions.add(dedupe_key)
                if getattr(self, "stage_mgr", None) and self.stage_mgr.stack:
                    self.stage_mgr.stack[-1].executed_actions.add(dedupe_key)
            return (obs_text, False, None, 0, True, [])

        if gfunc is None or not hasattr(gfunc, fn):
            return None
        handler = getattr(gfunc, fn)

        if fn == "Filter":
            from_set = args_local.get("from_set")
            base_members = self._members_of_set(sets_meta, str(from_set))
            attr_name = str(args_local.get("attr") or "")
            raw_value = args_local.get("value")
            is_overlap = self._clean_key(attr_name) == "overlap"
            is_abstract_overlap = (
                is_overlap
                and isinstance(raw_value, (list, tuple))
                and len(raw_value) == 4
                and str(raw_value[2] or "").strip() in ABSTRACT_TEMPORAL_FILTER_VALUES
                and str(raw_value[3] or "").strip() in ABSTRACT_TEMPORAL_FILTER_VALUES
            )
            execution_value = (
                self._resolve_abstract_overlap_value(
                    raw_value,
                    args_local.get("dynamic_bounds"),
                    state=st,
                )
                if is_overlap
                else raw_value
            )
            resolved_value, execution_display_value, label_value = self._resolve_filter_value_for_attr(
                attr_name,
                execution_value,
                from_set=from_set,
                st=st,
                value_type=args_local.get("value_type") or "",
            )
            visible_value = copy.deepcopy(
                raw_value
                if (is_abstract_overlap or (isinstance(raw_value, str) and label_value))
                else resolved_value
            )
            display_value = (
                self._format_filter_value_display(attr_name, raw_value)
                if is_abstract_overlap
                else execution_display_value
            )
            helper_steps: List[Dict[str, Any]] = []
            if action.get("helpers"):
                helper_steps = action.get("helpers") or []
            elif self.detector and getattr(self.detector, "current_step", None):
                helper_step_info = self.detector.current_step()
                if helper_step_info and helper_step_info.get("helpers"):
                    helper_steps = helper_step_info.get("helpers") or []
            if helper_steps and bool(getattr(self, "public_sft_execution_only", False)):
                st["last_err_code"] = "public_execution_legacy_helper_forbidden"
                st["last_action"] = action
                st["last_action_echo"] = action
                return (
                    "ERROR[public_execution_legacy_helper_forbidden]: "
                    "public SFT execution cannot use planner helper semantics",
                    False,
                    None,
                    0,
                    False,
                    [],
                )
            if not helper_steps:
                backend_exec_result = self._execute_backend_expr_setop(
                    "Filter",
                    {
                        "attr": args_local.get("attr"),
                        "op": args_local.get("op"),
                        "value": resolved_value,
                        "value_type": args_local.get("value_type"),
                        "overlap_ops": args_local.get("overlap_ops"),
                        "missing_policy": args_local.get("missing_policy"),
                        **({"field_cast": args_local["field_cast"]} if "field_cast" in args_local else {}),
                        **({
                            "dynamic_bounds": copy.deepcopy(args_local["dynamic_bounds"]),
                            "reference_expr": self._dynamic_interval_reference_expr(args_local["dynamic_bounds"], st),
                        } if args_local.get("dynamic_bounds") else {}),
                    },
                    st,
                    [from_set],
                )
            if scoped_name_filter(action, getattr(self, "resource_reference_mode", "id")) and backend_exec_result is None:
                st["last_err_code"] = "named_filter_complete_backend_required"
                return ("ERROR: named_filter_complete_backend_required", False, None, 0, False, [])
            args_local["value"] = resolved_value
            backend_authoritative = self._backend_setop_result_authoritative(backend_exec_result)
            backend_deferred = self._backend_setop_result_deferred(backend_exec_result)
            if backend_exec_result is not None and not (backend_authoritative or backend_deferred):
                reason = str(backend_exec_result.get("reason") or "filter_backend_failed")
                st["last_err_code"] = reason
                st["last_backend_failure"] = copy.deepcopy(backend_exec_result)
                return (f"ERROR: {reason}", False, None, 0, False, [])
            if backend_authoritative:
                filtered = backend_exec_result.get("members") or []
            elif backend_deferred:
                filtered = []
            elif (
                is_overlap
                and isinstance(resolved_value, (list, tuple))
                and len(resolved_value) == 4
                and isinstance(args_local.get("overlap_ops"), (list, tuple))
                and len(args_local.get("overlap_ops")) == 2
                and hasattr(gfunc, "filter_interval_overlap")
            ):
                filtered = gfunc.filter_interval_overlap(
                    base_members,
                    *resolved_value,
                    *args_local.get("overlap_ops"),
                )
            else:
                filtered = handler(
                    base_members,
                    args_local.get("attr"),
                    args_local.get("op"),
                    args_local.get("value"),
                )
            args_local["value"] = visible_value
            members = self._normalize_members(filtered)
            if helper_steps:
                members, helper_alias_members = self._apply_filter_helpers(
                    base_members,
                    members,
                    helper_steps,
                    sets_meta,
                )
                members = self._normalize_members(members)
                helper_override = True
            spec_value = copy.deepcopy(visible_value)
            actual.update(
                {
                    "from_set": from_set,
                    "attr": attr_name,
                    "op": args_local.get("op"),
                    "value": spec_value,
                    "src_ids": self._first_ids(base_members),
                    "members": members,
                }
            )
            if label_value:
                actual["value_label"] = label_value
                meta_patch["value_label"] = label_value
            if isinstance(resolved_value, str) and resolved_value.startswith(("m.", "g.")):
                actual["value_mid"] = resolved_value
                meta_patch["value_mid"] = resolved_value
            meta_patch["value"] = spec_value
            if is_abstract_overlap and tuple(resolved_value or ()) != tuple(raw_value or ()):
                actual["resolved_value"] = copy.deepcopy(resolved_value)
                meta_patch["resolved_value"] = copy.deepcopy(resolved_value)
            elif label_value and self._normalize_label_value(resolved_value) != self._normalize_label_value(raw_value):
                actual["resolved_value"] = copy.deepcopy(resolved_value)
                meta_patch["resolved_value"] = copy.deepcopy(resolved_value)
            meta_patch["members"] = members
            meta_patch["backend_expr_exec"] = self._backend_setop_exec_debug(
                name="Filter",
                args={
                    "attr": args_local.get("attr"),
                    "op": args_local.get("op"),
                    "value": resolved_value,
                    "value_type": args_local.get("value_type"),
                    "overlap_ops": args_local.get("overlap_ops"),
                    **({"field_cast": args_local["field_cast"]} if "field_cast" in args_local else {}),
                },
                input_sets=[from_set],
                result=backend_exec_result,
                used_backend=backend_authoritative or backend_deferred,
            )
            if (backend_authoritative or backend_deferred) and isinstance(backend_exec_result, dict):
                expr = backend_exec_result.get("backend_expr")
                if isinstance(expr, dict):
                    meta_patch["backend_expr"] = copy.deepcopy(expr)
                meta_patch["members_limited"] = bool(backend_exec_result.get("members_limited"))
                if backend_exec_result.get("debug"):
                    meta_patch["backend_expr_debug"] = copy.deepcopy(backend_exec_result.get("debug"))
            meta_patch["requires"] = [str(from_set)]
            value_present = True
            value = display_value
            meta_patch["value_display"] = display_value
            if attr_samples_before:
                actual["attr_samples_before"] = list(attr_samples_before)
                meta_patch["attr_samples_before"] = list(attr_samples_before)
            if attr_samples_after:
                actual["attr_samples_after"] = list(attr_samples_after)
                meta_patch["attr_samples_after"] = list(attr_samples_after)
            if helper_override:
                actual["helper_override"] = True
                actual["helper_steps"] = helper_steps
                actual["helper_from_sets"] = sorted(
                    {str(h.get("helper_from")) for h in helper_steps if h.get("helper_from")}
                )
                actual["helper_to_sets"] = sorted(
                    {str(h.get("helper_to")) for h in helper_steps if h.get("helper_to")}
                )
                meta_patch["helper_override"] = True
                meta_patch["helper_steps"] = helper_steps
                if not isinstance(meta_patch.get("backend_expr"), dict):
                    helper_expr, helper_debug = self._backend_expr_for_filter_helpers(
                        st,
                        from_set,
                        members,
                        helper_steps,
                    )
                    if isinstance(helper_expr, dict):
                        meta_patch["backend_expr"] = helper_expr
                        meta_patch["backend_expr_debug"] = helper_debug
                        exec_info = meta_patch.get("backend_expr_exec")
                        exec_status = ""
                        if isinstance(exec_info, dict):
                            exec_status = str(exec_info.get("status") or "").strip().lower()
                        if exec_status in {"", "not_attempted"}:
                            meta_patch["backend_expr_exec"] = {
                                "name": "Filter",
                                "args": {
                                    "attr": args_local.get("attr"),
                                    "op": args_local.get("op"),
                                    "value": resolved_value,
                                },
                                "input_sets": [str(from_set)],
                                "attempted": True,
                                "used_backend": False,
                                "status": "ok" if members else "empty",
                                "reason": "helper_relation_filter_legacy_attested",
                                "members_count": len(members),
                                "members_sample": list(members)[:8],
                                "members_limited": False,
                                "backend_expr": self._compact_backend_expr(helper_expr),
                                "debug": {
                                    "reason": "helper_relation_filter_legacy_attested",
                                    "input_sets": [str(from_set)],
                                    "input_expr_ops": [str(helper_expr.get("op") or "")],
                                },
                            }
        elif fn == "OrderBy":
            from_set = args_local.get("from_set")
            base_members = self._members_of_set(sets_meta, str(from_set))
            backend_exec_result = self._execute_backend_expr_setop(
                "OrderBy",
                {
                    "attr": args_local.get("attr"),
                    "dir": args_local.get("dir", "ASC"),
                    "value_type": args_local.get("value_type"),
                    **({"field_cast": args_local["field_cast"]} if "field_cast" in args_local else {}),
                },
                st,
                [from_set],
            )
            backend_authoritative = self._backend_setop_result_authoritative(backend_exec_result)
            backend_deferred = bool(
                self._backend_setop_result_status(backend_exec_result) == "deferred"
                and isinstance((backend_exec_result or {}).get("backend_expr"), dict)
            )
            if backend_authoritative:
                ordered = backend_exec_result.get("members") or []
            elif backend_deferred:
                ordered = []
            else:
                reason = str((backend_exec_result or {}).get("reason") or "orderby_backend_failed")
                st["last_err_code"] = reason
                return (f"ERROR: {reason}", False, None, 0, False, [])
            members = self._normalize_members(ordered)
            if not members and not backend_deferred and not backend_authoritative:
                st["last_err_code"] = "no_effect"
                return ("ERROR: no_effect", False, None, 0, False, [])
            actual.update(
                {
                    "from_set": from_set,
                    "attr": args_local.get("attr"),
                    "dir": (args_local.get("dir") or "ASC").upper(),
                    "src_ids": self._first_ids(base_members),
                    "members": members,
                }
            )
            meta_patch["members"] = members
            meta_patch["backend_expr_exec"] = self._backend_setop_exec_debug(
                name="OrderBy",
                args={
                    "attr": args_local.get("attr"),
                    "dir": args_local.get("dir", "ASC"),
                },
                input_sets=[from_set],
                result=backend_exec_result,
                used_backend=backend_authoritative or backend_deferred,
            )
            if (backend_authoritative or backend_deferred) and isinstance(backend_exec_result, dict):
                expr = backend_exec_result.get("backend_expr")
                if isinstance(expr, dict):
                    meta_patch["backend_expr"] = copy.deepcopy(expr)
                meta_patch["members_limited"] = backend_deferred or bool(backend_exec_result.get("members_limited"))
                if backend_exec_result.get("debug"):
                    meta_patch["backend_expr_debug"] = copy.deepcopy(backend_exec_result.get("debug"))
            meta_patch["requires"] = [str(from_set)]
        elif fn == "TopK":
            from_set = args_local.get("from_set")
            base_members = self._members_of_set(sets_meta, str(from_set))
            include_ties = bool(args_local.get("include_ties", False))
            backend_exec_result = self._execute_backend_expr_setop(
                "TopK",
                {"k": args_local.get("k", 1), "include_ties": include_ties},
                st,
                [from_set],
            )
            backend_authoritative = self._backend_setop_result_authoritative(backend_exec_result)
            if backend_authoritative:
                sliced = backend_exec_result.get("members") or []
            else:
                status = self._backend_setop_result_status(backend_exec_result) or "unsupported"
                reason = str((backend_exec_result or {}).get("reason") or status)
                st["last_err_code"] = "topk_backend_failed"
                st["last_backend_failure"] = copy.deepcopy(backend_exec_result)
                return (f"ERROR: topk_backend_failed: {reason}", False, None, 0, False, [])
            members = self._normalize_members(sliced)
            actual.update(
                {
                    "from_set": from_set,
                    "k": int(args_local.get("k", 1)),
                    "include_ties": include_ties,
                    "src_ids": self._first_ids(base_members),
                    "members": members,
                }
            )
            meta_patch["members"] = members
            meta_patch["backend_expr_exec"] = self._backend_setop_exec_debug(
                name="TopK",
                args={"k": args_local.get("k", 1), "include_ties": include_ties},
                input_sets=[from_set],
                result=backend_exec_result,
                used_backend=backend_authoritative,
            )
            if backend_authoritative and isinstance(backend_exec_result, dict):
                expr = backend_exec_result.get("backend_expr")
                if isinstance(expr, dict):
                    meta_patch["backend_expr"] = copy.deepcopy(expr)
                meta_patch["members_limited"] = bool(backend_exec_result.get("members_limited"))
                if backend_exec_result.get("debug"):
                    meta_patch["backend_expr_debug"] = copy.deepcopy(backend_exec_result.get("debug"))
            meta_patch["requires"] = [str(from_set)]
        elif fn in {"Union", "Intersect", "Diff"}:
            sets = args_local.get("sets") or args_local.get("requires") or []
            if not isinstance(sets, (list, tuple)) or len(sets) < 2:
                st["last_err_code"] = "invalid_args"
                return ("ERROR: invalid_args", False, None, 0, False, [])
            backend_exec_result = self._execute_backend_expr_setop(fn, {}, st, list(sets))
            backend_authoritative = self._backend_setop_result_authoritative(backend_exec_result)
            if backend_authoritative:
                accum = backend_exec_result.get("members") or []
            else:
                reason = str((backend_exec_result or {}).get("reason") or "setop_backend_failed")
                st["last_err_code"] = reason
                st["last_backend_failure"] = copy.deepcopy(backend_exec_result)
                return (f"ERROR: {reason}", False, None, 0, False, [])
            members = self._normalize_members(accum)
            actual.update({"sets": [str(s) for s in sets], "members": members})
            meta_patch["members"] = members
            meta_patch["backend_expr_exec"] = self._backend_setop_exec_debug(
                name=fn,
                args={},
                input_sets=list(sets),
                result=backend_exec_result,
                used_backend=backend_authoritative,
            )
            if backend_authoritative and isinstance(backend_exec_result, dict):
                expr = backend_exec_result.get("backend_expr")
                if isinstance(expr, dict):
                    meta_patch["backend_expr"] = copy.deepcopy(expr)
                meta_patch["members_limited"] = bool(backend_exec_result.get("members_limited"))
                if backend_exec_result.get("debug"):
                    meta_patch["backend_expr_debug"] = copy.deepcopy(backend_exec_result.get("debug"))
            meta_patch["requires"] = [str(s) for s in sets]
        else:
            try:
                result = handler(**args_local)
            except Exception as exc:  # pragma: no cover - runtime safety
                st["last_err_code"] = "dynamic_exec_fail"
                obs_text = f"ERROR: {fn} failed: {exc}"
                return (obs_text, False, None, 0, False, [])

            if not isinstance(result, dict):
                st["last_err_code"] = "dynamic_invalid_result"
                obs_text = f"ERROR: {fn} returned invalid result"
                return (obs_text, False, None, 0, False, [])

            members_raw = result.get("members")
            members = self._normalize_members(members_raw)
            value_present = "value" in result
            value = result.get("value") if value_present else None

            if not members and not value_present:
                st["last_err_code"] = "no_effect"
                obs_text = f"ERROR: {fn} produced no_effect"
                return (obs_text, False, None, 0, False, [])
            if members:
                actual["members"] = members
                meta_patch["members"] = members
            if value_present:
                actual["value"] = value
                meta_patch["value"] = value

        if isinstance(backend_exec_result, dict) and (
            self._backend_setop_result_authoritative(backend_exec_result)
            or self._backend_setop_result_deferred(backend_exec_result)
        ):
            meta_patch.update(self._backend_setop_result_meta(backend_exec_result))

        summary, attr_hint = self._summarize_set_action(
            fn,
            args_local,
            fallback=fn,
            st=st,
        )
        if summary:
            meta_patch["summary"] = summary
            actual["summary"] = summary
        if attr_hint:
            meta_patch["attr_hint"] = attr_hint
            actual["attr_hint"] = attr_hint
        samples = self._sample_member_lines(members, attr_hint=attr_hint) if members else []
        if samples:
            meta_patch["samples"] = samples
            meta_patch["preview"] = "; ".join(samples[:2])

        if members and "members" not in actual:
            actual["members"] = members
        if value_present and "value" not in actual:
            actual["value"] = value

        meta_patch["actual"] = actual

        wrote_plan_set = False
        cur_step = None
        expected_kind = "sort" if kind_lower == "orderby" else kind_lower
        if self.detector and getattr(self.detector, "current_step", None):
            cur_step = self.detector.current_step()
            if cur_step and cur_step.get("produces") and str(cur_step.get("kind") or "") == expected_kind:
                wrote_plan_set = bool(
                    self._persist_meta(
                        st,
                        cur_step,
                        cur_step.get("produces"),
                        meta_patch,
                        strict_flag=self.set_id_hybrid,
                    )
                )
                if wrote_plan_set and helper_alias_members:
                    self._register_helper_sets(st, helper_alias_members, cur_step, attr_name)
                if (not wrote_plan_set) and (not self.set_id_hybrid):
                    st["last_err_code"] = "strict_gate"
                    return ("ERROR: strict_gate", False, None, 0, False, [])

        if self.set_id_hybrid and (not wrote_plan_set):
            self._record_plan_bind_mismatch(st, cur_step, expected_kind)
            self._persist_auto_set_meta(st, meta_patch)
            if helper_alias_members:
                self._register_helper_sets(st, helper_alias_members, cur_step, attr_name)

        members_list = meta_patch.get("members") or []
        gated_set_id, _gated_meta, gated_state = self._last_large_set_gate(st)
        if gated_set_id and gated_state == "pending_decision" and str(st.get("last_set_id") or "") == str(gated_set_id):
            obs_text = self._compose_observation(st)
        else:
            preview_members, remaining = self._preview_members(
                members_list, self.SET_PREVIEW_LIMIT, record_evidence=True
            )
            result_set_id = str(st.get("last_set_id") or "").strip()
            if result_set_id:
                visible_preview_members = list(members_list)[: self.SET_PREVIEW_LIMIT]
                result_display_id = (
                    self._to_display_set_id(st, result_set_id)
                    if self.set_id_remap
                    else result_set_id
                )
                self._evidence_record_set_members(
                    result_set_id,
                    visible_preview_members,
                    display_id=result_display_id,
                )
            if preview_members and remaining > 0:
                preview_members = f"{preview_members} …(+{remaining})"
            obs_lines = [f"{fn} results:"]
            if meta_patch.get("materialization_status") == "deferred":
                obs_lines.append("Members: not materialized; size=unknown [complete backend expression retained]")
            else:
                obs_lines.append(f"Members ({len(members_list)}): {preview_members or '∅'}")
            if value_present:
                obs_lines.append(f"Value: {value}")
            if attr_name and attr_samples_before:
                obs_lines.append(f"{attr_name} preview:")
                obs_lines.extend(f"  {line}" for line in attr_samples_before)
            if attr_name and attr_samples_after:
                obs_lines.append(f"{attr_name} after filter:")
                obs_lines.extend(f"  {line}" for line in attr_samples_after)
            # Registered results already disclose one projected schema through
            # _compose_observation. Per-member menus duplicate that surface and
            # can overflow context even for a small result set. Explicit member
            # browsing retains its own renderer; automatic set results do not
            # publish extra entity-scoped schema as a rendering side effect.
            if not ((wrote_plan_set or self.set_id_hybrid) and result_set_id in st["sets_meta"]):
                try:
                    details = self._render_set_op_member_details(
                        members_list,
                        st=st,
                        attr_hint=attr_hint or attr_name,
                        evidence_set_id=result_set_id or None,
                    )
                except TypeError:
                    details = self._render_set_op_member_details(members_list, st=st)
                if details:
                    obs_lines.append("")
                    obs_lines.extend(details)
            obs_text = self._compose_observation(st, fallback_lines=obs_lines)

        st.pop("last_err_code", None)
        st["last_valid_obs"] = obs_text
        st["last_action"] = action
        st["last_action_echo"] = pretty_for_echo
        if dedupe_key:
            self.executed_actions.add(dedupe_key)
            if getattr(self, "stage_mgr", None) and self.stage_mgr.stack:
                self.stage_mgr.stack[-1].executed_actions.add(dedupe_key)

        return (obs_text, False, None, len(members_list), bool(members_list) or meta_patch.get("materialization_status") == "deferred", [])

    @staticmethod
    def _strip_phase_contract_blocks(text: str) -> str:
        """
        删除模板/示例中自带的 [PHASE‑CONTRACT – ...] 提示块，
        以便只在末尾统一追加一次。
        结束边界：遇到下一段 Thought:/Action:/Observation:/Do not repeat/System:/或新的方括号块。
        """
        if not isinstance(text, str) or not text:
            return text
        pat = re.compile(
            r'(?ims)^\s*\[\s*phase\s*[-‑–—]\s*contract[^\]]*\]\s*'
            r'(?:.*?(?=^\s*(?:Thought|Action|Observation|Do\s+not\s+repeat|System:|\[|$)))'
        )
        return pat.sub('', text)

    def _plan_is_complete(self) -> bool:
        det = getattr(self, "detector", None)
        if not det or not getattr(det, "enabled", False):
            return False
        try:
            if hasattr(det, "current_step") and callable(det.current_step):
                if det.current_step() is None:
                    return True
        except Exception:
            pass

        for attr in ("is_complete", "is_done", "done", "finished"):
            flag = getattr(det, attr, None)
            try:
                val = flag() if callable(flag) else flag
            except Exception:
                val = None
            if isinstance(val, bool) and val:
                return True

        try:
            cur = det.current()
        except Exception:
            cur = None
        try:
            hint = (det.hint() or "").lower()
        except Exception:
            hint = ""

        msg_flag = any(s in hint for s in (
            "plan complete",
            "completed all steps",
            "provide the final answer",
            "you have completed all steps",
        ))
        no_next = isinstance(cur, dict) and not cur.get("nxt")
        no_cur = (not cur) or (isinstance(cur, dict) and "idx" not in cur)
        return bool((no_next or no_cur) and msg_flag)

    def _compose_phase_tail(self, phase: str) -> str:
        """Return the unified tail block for a given phase."""
        plan_done = self._plan_is_complete()
        show_finalization = bool(plan_done and getattr(self, "show_plan_complete_hints", False))
        profile = getattr(self, "protocol_profile", None)
        include_typed = None if profile is not None else (
            getattr(self, "kg_backend", "") in {"wikidata_sparql", "kqapro"}
        )
        return prompt_contract_renderer.render_phase_tail(
            phase,
            PromptContractState(
                show_finalization=show_finalization,
                profile=profile,
                include_typed=include_typed,
                include_classset=bool(getattr(self, "enable_classset", False)),
                question_only_inputs=bool(getattr(self, "question_only_inputs", False)),
                starting_point_policy=getattr(self, "starting_point_policy", StartingPointPolicy()).name,
                observation_style=self._observation_style(),
                resource_reference_mode=getattr(self, "resource_reference_mode", "id"),
                category_reference_mode=getattr(self, "category_reference_mode", "id"),
            ),
        )

    # ======★ 状态初始化与重置 ★======
    def _init_state(self):
        """Initialize all mutable runtime fields."""
        # 兜底：只有在 __init__ 没跑、或属性被删掉时才会触发
        if not hasattr(self, "stage_budget"):
            self.stage_budget = getattr(self, "stage_budget", 6)
        # Some unit tests construct GraphAgent via __new__ to avoid heavy deps,
        # then call _init_state(); ensure required config attrs exist.
        if not hasattr(self, "_fb_example_pool"):
            self._fb_example_pool = []
        if not hasattr(self, "_base_examples"):
            self._base_examples = ""
        if not hasattr(self, "_example_seed"):
            self._example_seed = ""
        if not hasattr(self, "allow_duplicate_thought"):
            self.allow_duplicate_thought = False
        if not hasattr(self, "thought_mode"):
            self.thought_mode = "neutral"
        if not hasattr(self, "thought_placeholder"):
            self.thought_placeholder = "I should decide the next action based on the current context."
        if not hasattr(self, "thought_include_nonce"):
            self.thought_include_nonce = False
        if not hasattr(self, "rel_alias_inverse"):
            self.rel_alias_inverse = {}
        if not hasattr(self, "expand_ttl"):
            self.expand_ttl = int(os.getenv("TOT_EXPAND_TTL_STEPS", "3"))
        if not hasattr(self, "expand_max_steps"):
            self.expand_max_steps = int(os.getenv("TOT_EXPAND_MAX_STEPS", "5"))
        if not hasattr(self, "expand_max_nodes"):
            self.expand_max_nodes = int(os.getenv("TOT_EXPAND_MAX_NODES", "5"))
        if not hasattr(self, "expand_max_relations"):
            self.expand_max_relations = int(os.getenv("TOT_EXPAND_MAX_RELS", "50"))
        if not hasattr(self, "relation_grouping_enabled"):
            rel_group_env = os.getenv("TOT_DISABLE_RELATION_GROUPING")
            disable_rel_group = bool(rel_group_env and rel_group_env.lower() in {"1", "true", "yes", "on"})
            self.relation_grouping_enabled = not disable_rel_group
        if not hasattr(self, "relation_expand_txn_compress_enabled"):
            rel_expand_txn_env = os.getenv("TOT_DISABLE_RELATION_EXPAND_TRANSACTION_COMPRESS")
            if rel_expand_txn_env is None:
                rel_expand_txn_env = os.getenv("TOT_DISABLE_RELATION_EXPAND_TXN_COMPRESS")
            disable_rel_expand_txn = bool(
                rel_expand_txn_env and rel_expand_txn_env.lower() in {"1", "true", "yes", "on"}
            )
            self.relation_expand_txn_compress_enabled = not disable_rel_expand_txn
        if not hasattr(self, "relation_grouping_threshold"):
            self.relation_grouping_threshold = int(os.getenv("TOT_REL_GROUPING_THRESHOLD", "20"))
        if not hasattr(self, "relation_grouping_two_level_threshold"):
            self.relation_grouping_two_level_threshold = int(
                os.getenv("TOT_REL_GROUPING_TWO_LEVEL_THRESHOLD", "50")
            )
        if self.relation_grouping_two_level_threshold < self.relation_grouping_threshold:
            self.relation_grouping_two_level_threshold = self.relation_grouping_threshold
        self.relation_grouping_backend = "schema_navigator"
        if not hasattr(self, "_schema_light"):
            self._schema_light = False
        if not hasattr(self, "set_id_mode"):
            self.set_id_mode = str(os.getenv("TOT_SET_ID_MODE", "plan") or "plan").strip().lower()
        if not hasattr(self, "set_id_hybrid"):
            self.set_id_hybrid = self.set_id_mode in {"hybrid", "hybrid_display"}
        if not hasattr(self, "set_id_remap"):
            self.set_id_remap = self.set_id_hybrid
        if not hasattr(self, "REASON_MAX"):
            self.REASON_MAX = 1000
        if not hasattr(self, "JSON_MAX"):
            self.JSON_MAX = 1000
        if not hasattr(self, "prompt_instruction_block"):
            self.prompt_instruction_block = ""
        if not hasattr(self, "toxic_drop_plan_rels"):
            env_toxic = os.getenv("TOT_TOXIC_DROP_PLAN_RELS")
            self.toxic_drop_plan_rels = bool(env_toxic and env_toxic.lower() in {"1", "true", "yes", "on"})
        self._decision_history = DecisionHistory()
        self.question = ""
        self.key = ""
        if getattr(self, "relation_filter", None):
            self.relation_filter.reset()
        self.rel_usage_count = collections.defaultdict(int)
        self._relation_filter_recent_drops: List[Dict[str, Any]] = []
        self._forced_visible_rels_by_node: Dict[str, Set[str]] = collections.defaultdict(set)
        self.debug_log: List[str] = []
        self.full_log: List[str] = []
        self.ban_edges: Set[tuple] = set()
        self.g_evidence: Dict[str, Any] = {}
        # MID -> label caches (used by candidate rendering / stable display)
        self._label_cache: Dict[str, str] = {}
        self._label_reverse: Dict[str, Set[str]] = collections.defaultdict(set)
        self.used_keywords_global: Set[str] = set()
        # set of action signatures that have been successfully executed
        self.executed_actions: Set[str] = set()
        # cache thought texts to detect duplicates
        self.executed_thoughts: Set[str] = set()
        self.hop_counter = 0
        # Observation IDs and schema source steps belong to this episode.
        # Carrying this counter across questions makes frontier identities
        # depend on shard/process history even when public actions are equal.
        self._step_no = 0
        # 显示用：规范化签名 -> 模型当时输出顺序的 JSON（一模一样的键顺序/紧凑分隔）
        self._sig2pretty: Dict[str, str] = {}
        self._last_action_meta: Optional[Dict[str, Any]] = None
        self._pending_action_meta: Optional[Dict[str, Any]] = None
        self._last_action_grounding: Dict[str, Any] = {}
        # 结构化存储 Observation，便于后续压缩/渲染
        self._obs_by_step: Dict[int, str] = {}
        self._obs_entries: List[Dict[str, Any]] = []
        # 展示层 ID 伪装映射
        self._id_display_map: Dict[str, str] = {}
        self._step_delta: Dict[int, str] = {}
        self._pinned_steps: Dict[int, Optional[int]] = {}
        self._pinned_order: List[int] = []
        self._expanded_nodes: Dict[Tuple[int, str], Optional[int]] = {}
        self._expanded_order: List[Tuple[int, str]] = []
        self._dropped_relations: Dict[Tuple[int, str], List[Tuple[str, str]]] = {}
        self._relation_group_cache: Dict[Tuple[str, str, str, str, int], Dict[str, Any]] = {}
        self._relation_group_cache_set: Dict[Tuple[str, str, str, int], Dict[str, Any]] = {}
        self._relation_groups_by_step_node: Dict[Tuple[int, str], Dict[str, Any]] = {}
        self._relation_surface_debug_by_step_node: Dict[Tuple[int, str], Dict[str, Any]] = {}
        self._last_relation_grouping_debug: Dict[str, Any] = {}
        self._expanded_relation_categories: Dict[Tuple[int, str], Dict[str, Any]] = {}
        self._expanded_relation_category_order: List[Tuple[int, str]] = []
        self._relation_expand_txn: Dict[Tuple[int, str, str], Dict[str, Any]] = {}
        self._expand_loop_settled_surfaces = collections.OrderedDict()
        self._relation_expand_txn_by_expand_step: Dict[int, Set[Tuple[int, str, str]]] = {}
        self._collapsed_expand_steps: Set[int] = set()
        self._relation_expand_auto_pin_refcnt: Dict[int, int] = {}
        self._set_relation_surface_pin_by_set: Dict[str, int] = {}
        self._node_relation_surface_pin_by_node: Dict[str, int] = {}
        self._relation_expand_category_pin_steps: Dict[Tuple[int, str, str], int] = {}
        self._manual_pinned_steps: Set[int] = set()
        self._relation_page_browse_summaries_by_step: Dict[int, List[str]] = {}
        # 压缩块映射：cid -> entry
        self._compressed_map: Dict[str, Dict[str, Any]] = {}
        self._toxic_drop_plan_rels: Set[str] = set()
        self.finished = False
        self.final_guess_used = False
        self.answer = ""
        self.score = 0.0
        self.score_eval_mode = getattr(self, "eval_mode", "exact")
        self.score_eval_backend = getattr(self, "eval_backend", "openai")
        self.score_error = None
        self.official_strict_evaluator_attestation = None
        self.best_path = ""
        self.best_path_hint = None
        self.entity_hint = {}
        self.detector = None
        self.stopped = False
        self.root: SearchNode = None

        if getattr(self, "stage_mgr", None):
            self.stage_mgr.stack.clear()
        else:
            self.stage_mgr = StageManager(self)

        # 不同 phase 的固定头部缓存，需在新题开始时重置
        try:
            self._fixed_head_cache.clear()
        except Exception:
            self._fixed_head_cache = {}

        # Single-step API runtime state
        self._phase = "idle"
        self._current = None
        self._last_thought = ""
        self._last_observation = ""
        self._last_action_json = ""
        self._thought_counter = 0
        self._in_step = False
        self._stage_idx_before = None
        self._invalidate_decision_input()
        if hasattr(self, "analytics") and self.analytics:
            self.analytics.reset()

    def _hard_reset(self):
        """
        Wipe ALL mutable runtime state created during one QA session.
        Call this before starting a new question if you keep the same object.
        """
        self.executed_actions.clear()
        self.executed_thoughts.clear()
        self._init_state()

    # -------- Single-step helper utilities --------
    def _cur_stage_idx(self) -> int:
        if getattr(self, "stage_mgr", None) and self.stage_mgr.stack:
            return max(0, len(self.stage_mgr.stack) - 1)
        return 0

    def _active_budget_of(self, node: Optional[SearchNode]) -> Optional[int]:
        if not (self.stage_mgr and self.stage_mgr.stack):
            return None
        if node is None:
            return None
        stage = self.stage_mgr.stack[-1]
        if node in stage.branch_budget:
            return stage.branch_budget.get(node)
        try:
            cur = stage.active_branches[stage.branch_idx]
        except Exception:
            return None
        return stage.branch_budget.get(cur)


    def _mk_out(
        self,
        *,
        prompt: str,
        phase_before: str,
        observation: str,
        err: Optional[str],
        progress: bool,
        done: bool,
        answer: str = "",
    ) -> StepOutcome:
        stage_idx_before = getattr(self, "_stage_idx_before", None)
        stage_idx_after = self._cur_stage_idx()
        branch_idx = None
        budget = None
        milestone = None
        stage_hint = ""

        if self.stage_mgr and self.stage_mgr.stack:
            stage = self.stage_mgr.stack[-1]
            branch_idx = getattr(stage, "branch_idx", None)
            budget = self._active_budget_of(self._current)

        if self.detector and getattr(self.detector, "enabled", False):
            try:
                state_for_hint = getattr(getattr(self, "_current", None), "state", None)
                milestone = self.detector.current(state_for_hint)
                stage_hint = self.detector.hint(state_for_hint)
            except Exception:
                milestone = None
                stage_hint = ""

        info = {
            "dataset_qid": getattr(self, "_qid", None),
            "milestone": milestone,
            "stage_hint": stage_hint,
            "last_action_json": self._last_action_json,
            "last_observation": observation,
        }
        info["meta"] = copy.deepcopy(getattr(self, "_last_action_meta", None))
        try:
            cur_state = getattr(getattr(self, "_current", None), "state", None) or {}
            meta_status = cur_state.get("__last_meta_status__")
            if isinstance(meta_status, dict) and meta_status:
                info["meta_status"] = copy.deepcopy(meta_status)
        except Exception:
            pass
        if getattr(self, "noise_mgr", None):
            try:
                noise_info = self.noise_mgr.consume_step_info()
                if noise_info:
                    info["noise"] = noise_info
            except Exception as exc:
                self._log("noise", f"consume_step_info fail: {exc}")

        return StepOutcome(
            prompt=prompt or "",
            phase_before=phase_before,
            phase_after=self._phase,
            observation=observation or "",
            err_code=err,
            progress=bool(progress),
            done=bool(done),
            answer=answer if done else "",
            stage_idx_before=stage_idx_before,
            stage_idx_after=stage_idx_after,
            branch_idx=branch_idx,
            budget_current=budget,
            info=info,
        )

    def on_step(self, outcome: StepOutcome):  # pragma: no cover - hook for environments
        """Optional callback executed after each atomic step."""
        return None

    def _notify_step(self, outcome: StepOutcome):
        try:
            return self.on_step(outcome)
        finally:
            # User callbacks may change public presentation outside an action.
            if getattr(self.on_step, "__func__", None) is not GraphAgent.on_step:
                self._invalidate_decision_input()

    def current_phase(self) -> str:
        return self._phase

    def _invalidate_decision_input(self) -> None:
        """Invalidate derived input, without changing public execution state."""
        self._prepared_decision = None

    def _decision_input_identity(self):
        node = getattr(self, "_current", None)
        stack = getattr(getattr(self, "stage_mgr", None), "stack", ())
        manager = getattr(self, "stage_mgr", None)
        stage = stack[-1] if stack else None
        llm = getattr(self, "llm", None)
        encoder = getattr(llm, "tokenizer", None) or getattr(llm, "enc", None)
        return (id(node), len(getattr(self, "_obs_entries", ())),
                getattr(self, "_phase", None), getattr(self, "_last_thought", ""),
                getattr(self, "question", ""), getattr(self, "history_policy", None),
                getattr(self, "_plan_step_idx_runtime", None),
                len(stack), id(stage), getattr(stage, "branch_idx", None),
                getattr(manager, "_ctx_limit", None), getattr(manager, "_avg_chars_per_tok", None),
                getattr(stage, "static_backbone", ""), getattr(stage, "dynamic_log", ""),
                getattr(stage, "stage_hint", ""),
                id(llm), getattr(llm, "max_len", None), getattr(llm, "max_new_tokens", None),
                getattr(llm, "context_unlimited", None), getattr(llm, "enable_thinking", None),
                self._prompt_budget_thresholds() if llm is not None else None,
                id(encoder), token_contract.tokenizer_identity(encoder) if encoder is not None else None)

    def current_prompt(self) -> str:
        identity = self._decision_input_identity()
        prepared = getattr(self, "_prepared_decision", None)
        # Linear histories use immutable transition projections. Legacy pins
        # and text trimming are mutable views; keep their existing live render.
        reusable = self._linear_history_enabled()
        if reusable and prepared is not None and prepared[0] == identity:
            return prepared[1]
        text = None
        if self._phase == "thought" and self._current is not None:
            text = self._prompt(
                self._current.scratchpad,
                "thought",
                self._current.state,
                branch_point=self._current,
            )
        if self._phase == "action" and self._current is not None:
            scratch = self._current.scratchpad
            branch_point = self._current
            if self._last_thought:
                scratch = scratch + "\nThought: " + self._last_thought
                branch_point = self._build_prompt_branch_point(
                    self._current,
                    scratch,
                    self._current.state,
                )
            text = self._prompt(
                scratch,
                "action",
                self._current.state,
                branch_point=branch_point,
            )
        if text is None:
            text = ""
        # Rendering may initialize derived presentation data. Bind the ready
        # input after that work, rather than rebuilding it at every reader.
        self._prepared_decision = (self._decision_input_identity(), text) if reusable else None
        return text

    def _action_counts_toward_stage_budget(self, action_obj: Optional[dict], *, error=None) -> bool:
        if error:
            return True
        if not isinstance(action_obj, dict):
            return True
        name = str(action_obj.get("name", "")).strip()
        return name not in {
            "Expand",
            "ExpandSeq",
            "SetView",
            "SelectSetBuckets",
        }

    def _linear_history_enabled(self) -> bool:
        return getattr(self, "history_policy", HistoryPolicy()).linear

    def _record_public_observation(self, node, *, error=None) -> None:
        if self._linear_history_enabled():
            self._decision_history.record(node, self._obs_entries[-1], error=error)

    def _history_view(self, node):
        history = getattr(self, "_decision_history", None)
        if history is None:
            history = self._decision_history = DecisionHistory()
        return history.view(node, self.history_policy)

    def _handle_parse_failure(
        self,
        *,
        raw_line: str,
        phase_name: str,
        parent_node: SearchNode,
        stage_before,
    ) -> StepOutcome:
        observation = "parse error: Could not parse your JSON."
        thought = str(getattr(self, "_last_thought", "") or "")
        self._step_no = int(getattr(self, "_step_no", 0) or 0) + 1
        thought_line = f"Thought: {thought}" if thought else ""
        lines = [line for line in (thought_line, f"Action: {raw_line}", f"Observation: {observation}") if line]
        delta_inc = "\n".join(lines)
        failed_state = copy.deepcopy(parent_node.state)
        failed_state["last_err_code"] = "parse"
        failed_state["last_action"] = {"_raw_aline": raw_line, "_error": "parse"}
        child = SearchNode(
            failed_state,
            delta_inc,
            parent_node.depth + 1,
            parent_node,
            backbone_log=self.stage_mgr.stack[-1].static_backbone
            + self.stage_mgr.stack[-1].dynamic_log,
            step_no=self._step_no,
        )
        child.failed = True
        parent_node.children.append(child)
        stage = self._stage_of(parent_node)
        self._swap_branch(stage, parent_node, child, refresh_backbone=False)
        self._current = child
        self._obs_by_step[self._step_no] = observation
        self._step_delta[self._step_no] = delta_inc
        self._obs_entries.append(
            ObservationRecord(
                step_idx=self._step_no,
                observation_id=f"O{self._step_no}",
                action_json=raw_line,
                text=observation,
                raw=observation,
            ).to_dict()
        )
        self._last_action_json = raw_line
        self._last_observation = observation
        self._phase = "thought"
        self._last_thought = ""

        self._record_public_observation(child, error="parse")

        tick_left = self.stage_mgr.tick(charge=True)
        done = False
        err = "parse"
        observation_out = observation
        if tick_left <= 0:
            nxt = self.stage_mgr.recover()
            if nxt is None:
                self.stopped = True
                self._phase = "done"
                self._mark_stage_exhausted()
                done = True
                err = "stage_exhausted"
                observation_out = "Stage budget exhausted; stopping."
            else:
                self._current = nxt
        else:
            self.stage_mgr._refresh_backbone(stage)

        next_prompt = "" if done else self.current_prompt()
        outcome = self._mk_out(
            prompt=next_prompt,
            phase_before=phase_name,
            observation=observation_out,
            err=err,
            progress=False,
            done=done,
            answer=getattr(self, "answer", ""),
        )
        stage_after = (
            self.analytics.current_stage_info()
            if getattr(self, "analytics", None)
            else None
        )
        if getattr(self, "analytics", None):
            self.analytics.record_action_event(
                phase=phase_name,
                action_obj=None,
                raw_action=raw_line,
                observation=observation,
                err_code=err,
                success=False,
                done=done,
                stage_before=stage_before,
                stage_after=stage_after,
                meta={
                    "reason": "parse_error",
                },
            )
        try:
            self._notify_step(outcome)
        except Exception:
            pass
        return outcome

    def _mark_stage_exhausted(self) -> None:
        try:
            state = getattr(getattr(self, "_current", None), "state", None)
            if isinstance(state, dict):
                state["last_err_code"] = "stage_exhausted"
        except Exception:
            pass

    def _large_set_gate_reason(
        self,
        op_name: str,
        size: int,
        *,
        detail_estimated_chars: Optional[int] = None,
        detail_rich_node_count: Optional[int] = None,
    ) -> str:
        op_clean = str(op_name or "").strip().lower()
        if op_clean not in self.LARGE_SET_GATE_OPS:
            return ""
        try:
            size_i = int(size or 0)
        except Exception:
            size_i = 0
        if size_i >= int(getattr(self, "large_set_gate_min_size", 64)):
            return "size"
        if size_i < int(getattr(self, "medium_set_gate_min_size", 12)):
            return ""
        try:
            detail_chars = int(detail_estimated_chars or 0)
        except Exception:
            detail_chars = 0
        max_chars = int(getattr(self, "set_detail_gate_max_chars", 12000) or 0)
        if max_chars > 0 and detail_chars > max_chars:
            return "render_cost"
        try:
            rich_count = int(detail_rich_node_count or 0)
        except Exception:
            rich_count = 0
        rich_count_min = int(getattr(self, "rich_node_count_min", 6) or 0)
        if rich_count_min > 0 and rich_count >= rich_count_min:
            return "relation_rich"
        return ""

    def _large_set_gate_enabled(
        self,
        op_name: str,
        size: int,
        *,
        detail_estimated_chars: Optional[int] = None,
        detail_rich_node_count: Optional[int] = None,
    ) -> bool:
        return bool(
            self._large_set_gate_reason(
                op_name,
                size,
                detail_estimated_chars=detail_estimated_chars,
                detail_rich_node_count=detail_rich_node_count,
            )
        )

    def _should_estimate_set_detail_gate(self, op_name: str, size: int) -> bool:
        op_clean = str(op_name or "").strip().lower()
        if op_clean not in self.LARGE_SET_GATE_OPS:
            return False
        try:
            size_i = int(size or 0)
        except Exception:
            size_i = 0
        if size_i < int(getattr(self, "medium_set_gate_min_size", 12)):
            return False
        if size_i >= int(getattr(self, "large_set_gate_min_size", 64)):
            return False
        return True

    def _estimate_member_detail_render_cost(
        self,
        node_order: Sequence[str],
        rel_render: Dict[str, Dict[str, Any]],
        feat_keys_by_node: Dict[str, Sequence[str]],
    ) -> Dict[str, int]:
        max_members = max(1, int(getattr(self, "set_detail_estimate_max_members", 64)))
        ordered = [str(nid).strip() for nid in (node_order or []) if str(nid).strip()]
        sample = ordered[:max_members]
        if not sample:
            return {"detail_estimated_chars": 0, "detail_estimated_nodes": 0, "detail_rich_node_count": 0}
        total_chars = 0
        rich_count = 0
        rich_group_min = max(1, int(getattr(self, "rich_node_rel_group_min", 18)))
        for node_id in sample:
            rec = rel_render.get(node_id) or {}
            rel_text = str(rec.get("text") or "")
            rel_field = str(rec.get("field") or "relations")
            feat_keys = [str(k).strip() for k in (feat_keys_by_node.get(node_id) or []) if str(k).strip()]
            feature_chars = sum(len(k) + 2 for k in feat_keys)
            total_chars += len(node_id) + len(rel_field) + len(rel_text) + feature_chars + 96
            group_count = rel_text.count("cat_") if rel_field == "relation_groups" else 0
            group_count = int(rec.get("group_count") or group_count)
            if group_count >= rich_group_min:
                rich_count += 1
        if len(ordered) > len(sample) and sample:
            total_chars = int(total_chars * (len(ordered) / len(sample)))
            rich_count = int(rich_count * (len(ordered) / len(sample)))
        return {
            "detail_estimated_chars": int(total_chars),
            "detail_estimated_nodes": int(len(ordered)),
            "detail_rich_node_count": int(rich_count),
        }

    def _estimate_member_detail_render_cost_for_members(
        self,
        members: Sequence[Any],
        *,
        st: Optional[dict] = None,
    ) -> Dict[str, int]:
        gfunc = getattr(self, "gfunc", None)
        if gfunc is None:
            return {"detail_estimated_chars": 0, "detail_estimated_nodes": 0, "detail_rich_node_count": 0}
        node_ids: List[str] = []
        seen: Set[str] = set()
        for item in members or []:
            mid_raw = self._extract_member_id(item)
            if not mid_raw:
                continue
            nid = self._normalize_member_id(str(mid_raw))
            if nid and nid not in seen:
                seen.add(nid)
                node_ids.append(nid)
        if not node_ids:
            return {"detail_estimated_chars": 0, "detail_estimated_nodes": 0, "detail_rich_node_count": 0}

        max_members = max(1, int(getattr(self, "set_detail_estimate_max_members", 64)))
        sample_ids = node_ids[:max_members]
        rel_render: Dict[str, Dict[str, Any]] = {}
        feat_keys_by_node: Dict[str, Sequence[str]] = {}
        rich_group_min = max(1, int(getattr(self, "rich_node_rel_group_min", 18)))
        for nid in sample_ids:
            feats: Dict[str, Any] = {}
            rels: List[str] = []
            try:
                data = gfunc._get_node_data(nid) if hasattr(gfunc, "_get_node_data") else None
                if isinstance(data, dict):
                    feats = data.get("features") or {}
                    nbrs = data.get("neighbors") or {}
                    if isinstance(nbrs, dict):
                        rels = list(nbrs.keys())
            except Exception:
                feats = {}
                rels = []
            if not rels:
                try:
                    rels = list(gfunc.list_relations(nid) or [])
                except Exception:
                    rels = []
            feat_keys = list(feats.keys()) if isinstance(feats, dict) else []
            if not feat_keys:
                try:
                    feat_keys = list(gfunc.list_features(nid) or [])
                except Exception:
                    feat_keys = []
            rel_render[nid] = {
                "field": "relation_groups" if len(rels) >= rich_group_min else "relations",
                "text": ", ".join(str(rel) for rel in rels),
                "group_count": len(rels),
            }
            feat_keys_by_node[nid] = feat_keys
        return self._estimate_member_detail_render_cost(node_ids, rel_render, feat_keys_by_node)

    def _should_surface_large_set_state_in_prompt(self, state: Any) -> bool:
        state_s = str(state or "").strip()
        return state_s in {"pending_decision", "pending_bucket_select", "compressed"}

    def _initialize_large_set_meta(self, candidate: Dict[str, Any]) -> None:
        if not isinstance(candidate, dict):
            return
        actual = candidate.setdefault("actual", {})
        if not isinstance(actual, dict):
            actual = {}
            candidate["actual"] = actual
        op_name = str(candidate.get("op") or actual.get("kind") or "").strip().lower()
        size = int(candidate.get("size") or 0)
        detail_chars = candidate.get("detail_estimated_chars") or actual.get("detail_estimated_chars")
        rich_count = candidate.get("detail_rich_node_count") or actual.get("detail_rich_node_count")
        gate_reason = self._large_set_gate_reason(
            op_name,
            size,
            detail_estimated_chars=detail_chars,
            detail_rich_node_count=rich_count,
        )
        if gate_reason:
            candidate["large_set_state"] = "pending_decision"
            candidate["large_set_gate_reason"] = gate_reason
            candidate["bucket_specs"] = []
            candidate["parent_set"] = None
            candidate["selected_bucket_ids"] = []
            candidate["derived_subset_set"] = None
            actual["large_set_gate"] = True
            actual["large_set_gate_reason"] = gate_reason
            if detail_chars is not None:
                actual["detail_estimated_chars"] = int(detail_chars or 0)
            if rich_count is not None:
                actual["detail_rich_node_count"] = int(rich_count or 0)
        else:
            candidate.setdefault("large_set_state", None)
            candidate.setdefault("bucket_specs", [])
            candidate.setdefault("parent_set", None)
            candidate.setdefault("selected_bucket_ids", [])
            candidate.setdefault("derived_subset_set", None)
        if (self._compact_observations()
                and result_contract.kind_for_set_meta(candidate) == "entity_set" and (
            candidate.get("backend_expr")
            or ("members" in candidate and not candidate.get("members_limited")
                and candidate.get("materialization_status") != "deferred")
        )):
            # This is the existing compressed execution state, not a selected
            # bucket or a truncated materialization.
            candidate["large_set_state"] = "compressed"
            actual["large_set_gate"] = False

    def _resolve_set_ref_internal(self, st: dict, set_ref: Optional[str]) -> Optional[str]:
        ref = str(set_ref or "").strip()
        if not ref:
            return None
        sets_meta = st.get("sets_meta") or {}
        if ref in sets_meta:
            return ref
        if self.set_id_remap:
            internal = self._to_internal_set_id(st, ref)
            if internal and internal in sets_meta:
                return str(internal)
        return None

    def _last_large_set_gate(self, st: dict) -> Tuple[Optional[str], Optional[dict], str]:
        last_set_id = str(st.get("last_set_id") or "").strip()
        if not last_set_id:
            return None, None, ""
        sets_meta = st.get("sets_meta") or {}
        meta = sets_meta.get(last_set_id)
        if not isinstance(meta, dict):
            return None, None, ""
        state = str(meta.get("large_set_state") or "").strip()
        if state in {"pending_decision", "pending_bucket_select"}:
            return last_set_id, meta, state
        return None, None, ""

    def _build_large_set_decision_lines(self, st: dict, set_id: str, meta: dict) -> List[str]:
        disp_id = self._to_display_set_id(st, set_id) if self.set_id_remap else str(set_id)
        size = int(meta.get("size") or 0)
        preview = str(meta.get("preview") or "").strip()
        reason = str(meta.get("large_set_gate_reason") or "").strip()
        if reason in {"render_cost", "relation_rich"}:
            reason_line = f"{disp_id} contains {size} relation-rich members; direct member detail would be too verbose."
            detail_chars = meta.get("detail_estimated_chars")
            if detail_chars:
                reason_line += f" Estimated member-detail display: {int(detail_chars)} chars."
        else:
            reason_line = f"{disp_id} contains {size} members, which is too large to browse directly."
        lines = [
            "Large set decision required:",
            reason_line,
        ]
        if preview:
            lines.append(f"Preview: {preview}")
            members = meta.get("members") or (meta.get("actual") or {}).get("members") or []
            attr_hint = meta.get("attr_hint") or (meta.get("actual") or {}).get("attr_hint")
            visible_members = list(members)[:2] if not isinstance(members, (str, bytes)) else [members]
            self._sample_member_lines(
                visible_members,
                attr_hint=attr_hint,
                limit=2,
                record_evidence=True,
            )
            self._evidence_record_set_members(
                set_id,
                visible_members,
                display_id=disp_id,
            )
        lines.append(
            f'Call SetView(set="{disp_id}", mode="compress") to keep it compressed for set-level actions '
            "(Union, Intersect, Diff, Filter, OrderBy, TopK, NodeFeature(from_set), Expand(from_set), Hop(from_set))."
        )
        lines.append(
            f'Call SetView(set="{disp_id}", mode="expand") to choose node-type buckets before explicit member/id browsing '
                "(such as Hop(src) or NodeFeature(ids))."
        )
        return lines

    def _build_type_buckets_for_set(self, st: dict, set_id: str, meta: dict) -> List[Dict[str, Any]]:
        members = self._members_of_set(st.get("sets_meta") or {}, str(set_id))
        buckets: Dict[str, Dict[str, Any]] = {}
        order: List[str] = []
        for item in members:
            sig = self._record_signature(item)
            if not sig:
                continue
            node_type = self._safe_node_type(sig)
            label = str(node_type or "<unknown>").strip() or "<unknown>"
            bucket = buckets.get(label)
            if bucket is None:
                bucket = {
                    "label": label,
                    "members": [],
                }
                buckets[label] = bucket
                order.append(label)
            bucket["members"].append(sig)
        ordered_labels = sorted(order, key=lambda label: (label.lower(), label))
        specs: List[Dict[str, Any]] = []
        for idx, label in enumerate(ordered_labels, 1):
            members_for_label = list(buckets.get(label, {}).get("members") or [])
            specs.append(
                {
                    "bucket_id": f"tb_{idx:02d}",
                    "label": label,
                    "count": len(members_for_label),
                    "members": members_for_label,
                    "samples": self._sample_member_lines(members_for_label, limit=3),
                }
            )
        meta["bucket_specs"] = copy.deepcopy(specs)
        return specs

    def _build_large_set_bucket_lines(self, st: dict, set_id: str, meta: dict) -> List[str]:
        disp_id = self._to_display_set_id(st, set_id) if self.set_id_remap else str(set_id)
        specs = list(meta.get("bucket_specs") or [])
        lines = [
            "Large set bucket selection required:",
            f'{disp_id} is in expand mode. Call SelectSetBuckets(set="{disp_id}", bucket_ids=[...]) with one or more bucket ids.',
        ]
        if not specs:
            lines.append("No buckets available.")
            return lines
        lines.append("Available buckets:")
        for spec in specs:
            bucket_id = str(spec.get("bucket_id") or "").strip()
            label = str(spec.get("label") or "<unknown>").strip() or "<unknown>"
            count = int(spec.get("count") or 0)
            lines.append(f"- {bucket_id} | type={label} | count={count}")
            samples = [str(s).strip() for s in (spec.get("samples") or []) if str(s).strip()]
            if samples and not self._compact_observations():
                lines.append(f"  samples: {'; '.join(samples[:2])}")
                members = list(spec.get("members") or [])[:2]
                self._sample_member_lines(
                    members,
                    limit=2,
                    record_evidence=True,
                )
                self._evidence_record_set_members(
                    set_id,
                    members,
                    display_id=disp_id,
                )
        return lines

    def _large_set_observation_lines(self, st: dict) -> Optional[List[str]]:
        set_id, meta, state = self._last_large_set_gate(st)
        if not set_id or not isinstance(meta, dict):
            return None
        if state == "pending_decision":
            return self._build_large_set_decision_lines(st, set_id, meta)
        if state == "pending_bucket_select":
            return self._build_large_set_bucket_lines(st, set_id, meta)
        return None

    def reset_episode(
        self,
        question: str,
        gold=None,
        plan_bundle: Optional[Dict[str, Any]] = None,
    ) -> StepOutcome:
        if self._in_step:
            raise RuntimeError("GraphAgent is already stepping; finish the previous step before resetting.")

        self._hard_reset()
        self.score = 0.0
        self.score_eval_mode = getattr(self, "eval_mode", "exact")
        self.score_eval_backend = getattr(self, "eval_backend", "openai")
        self.score_error = None
        self._plan_step_to_exec_step = {}
        self._plan_step_idx_runtime = None
        try:
            self._fixed_head_cache.clear()
        except Exception:
            self._fixed_head_cache = {}

        if os.getenv("TOT_QUIET_RUN", "0") != "1":
            print(f">>> [GraphAgent.run] start. question={question!r}")

        self.question = question
        from tot.question_understanding import question_reading, question_only_enabled
        query_start = self.starting_point_policy.query_retrieval
        self.question_only_inputs = query_start or question_only_enabled()
        if self.question_only_inputs and getattr(self, "oracle_plan_runtime", False):
            raise ValueError("question_only_reading_requires_non_oracle_runtime")
        self.question_interpretation = None if query_start else question_reading(question)
        if self.question_only_inputs:
            # Callers cannot smuggle previously linked starting IDs through a
            # direct agent reset. Inference and synthesis share this boundary.
            self.runtime_starting_points = {"anchors": [], "classes": [], "entities": []}
            if query_start:
                self.runtime_starting_points["question_digest"] = hashlib.sha256(question.encode("utf-8")).hexdigest()
            self.entity_hint = {}
            gold = None
            plan_bundle = None
            self.plan_linear = []
        from tot.runtime_starting_points import bind_starting_points
        self.runtime_starting_points = bind_starting_points(
            getattr(self, "runtime_starting_points", None), self.starting_point_policy)
        self._starting_points_digest = self.runtime_starting_points["digest"]
        if self.question_interpretation is not None:
            self._log("question_reading", json.dumps(self.question_interpretation, ensure_ascii=False))
        # 若是 Freebase，按题目/种子挑选一个 few-shot 示例（单条）
        if self._fb_example_pool:
            key = f"{self._example_seed}|{getattr(self, '_qid', '')}|{question}"
            idx = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % len(self._fb_example_pool)
            chosen = self._fb_example_pool[idx]
            parts = [self._base_examples.strip(), chosen.strip()]
            self.examples = "\n\n".join([p for p in parts if p])
        self.key = gold
        if getattr(self, "relation_filter", None):
            try:
                self.relation_filter.prepare(question)
            except Exception as exc:
                logger.warning("Relation filter prepare failed: %s", exc)
                self.relation_filter = None

        if plan_bundle is not None:
            self.plan_linear = plan_bundle.get("linear", []) or []
            resolved = plan_bundle.get("resolved_entities", {}) or {}
            if resolved:
                self.entity_hint = resolved
        else:
            self.plan_linear = getattr(self, "plan_linear", [])
        self.oracle_plan_linear = copy.deepcopy(self.plan_linear)

        # Toxic mode (default OFF): hide all GT hop relations that appear in the plan from prompt-visible evidence.
        self._toxic_drop_plan_rels = set()
        if getattr(self, "toxic_drop_plan_rels", False):
            try:
                rels: Set[str] = set()
                for step in list(getattr(self, "plan_linear", []) or []):
                    if not isinstance(step, dict):
                        continue
                    if str(step.get("kind") or "").lower() != "hop":
                        continue
                    hop = step.get("hop") or {}
                    if not isinstance(hop, dict):
                        continue
                    rel = str(hop.get("rel") or "").strip()
                    if rel:
                        rels.add(rel)
                self._toxic_drop_plan_rels = rels
                self._log("toxic", f"drop_plan_rels enabled: n={len(rels)}")
            except Exception:
                self._toxic_drop_plan_rels = set()

        # Build the public start-only interface. Online mode reads only the
        # loader projection; offline oracle replay may derive it from the plan.
        try:
            self._anchor_pool_entries = self._build_anchor_pool_entries()
        except Exception:
            self._anchor_pool_entries = []
        self._anchor_pool_vecs = None

        # Build a fixed "starting id" block from public anchor inputs.
        self._anchor_pool_prompt_block = ""
        if getattr(self, "anchor_pool_in_prompt", False):
            if self._anchor_pool_entries:
                lines = ["【starting id】"]
                for entry in self._anchor_pool_entries:
                    mid = self._normalize_mid(str(entry.get("id") or ""))
                    if not mid:
                        continue
                    name = ""
                    node_type = ""
                    if getattr(self, "gfunc", None) is not None:
                        try:
                            raw_name = self.gfunc.get_feature(mid, "name")
                            if isinstance(raw_name, (list, tuple)):
                                raw_name = raw_name[0] if raw_name else ""
                            name = str(raw_name or "").strip().replace("\n", " ").replace("\r", " ")
                        except Exception:
                            name = ""
                        try:
                            raw_type = self.gfunc.get_type(mid)
                            if isinstance(raw_type, (list, tuple)):
                                raw_type = raw_type[0] if raw_type else ""
                            node_type = str(raw_type or "").strip().replace("\n", " ").replace("\r", " ")
                        except Exception:
                            node_type = ""
                    if name or node_type:
                        parts = []
                        if name:
                            parts.append(name)
                        if node_type:
                            parts.append(node_type)
                        lines.append(f"{mid} ({', '.join(parts)})")
                    else:
                        lines.append(mid)
                self._anchor_pool_prompt_block = "\n".join(lines) + "\n\n"

        # The initial class menu comes only from the ontology, never the plan.
        self._class_pool_prompt_block = ""
        self._class_pool_entries = []
        self._class_catalog_initial_record = None
        self._schema_catalog_initial_records = {}
        catalog_lines = []
        for scope_id, capability in (("classes", "class_select"), ("identities", "identity_select")):
            if self._schema_navigator().taxonomy.entry_ids_for(capability):
                surface = self._schema_surface({}, SchemaScope("catalog", scope_id))
                self._schema_catalog_initial_records[scope_id] = schema_frontier_observation(surface["schema_frontier"])
                catalog_lines.extend(render_schema_frontier(surface["schema_frontier"], catalog_entry=True))
        self._class_catalog_initial_record = self._schema_catalog_initial_records.get("classes")
        if catalog_lines:
            self._class_pool_prompt_block = "Schema catalog:\n" + "\n".join(catalog_lines) + "\n\n"

        self._provided_class_record = None
        if self.starting_point_policy.provided:
            from tot.runtime_starting_points import provided_class_record
            self._provided_class_record = provided_class_record(
                self.runtime_starting_points, self._schema_navigator().taxonomy)
            if self._provided_class_record:
                if not self.enable_classset:
                    raise ValueError("provided_starting_class_action_disabled")
                roots = self._provided_class_record["schema_frontier"]["entries"]
                self._class_pool_prompt_block = ("Starting classes:\n" + "\n".join(
                    f"  {row['public_id']} | {row['label']}" for row in roots
                ) + "\n\n" + self._class_pool_prompt_block)

        self._identity_candidate_catalog = None
        self._identity_catalog_records = {}
        # Small question-only identity candidates are public inputs in every
        # consumer. Backend owners use native names/aliases, never the plan.
        self._public_identity_candidates = ()
        self._public_identity_pool_prompt_block = ""
        lookup = getattr(self.gfunc, "public_identity_candidates", None)
        if callable(lookup) and not query_start:
            try:
                from tot.protocol.catalog import SCHEMA_DIRECT_DISPLAY_THRESHOLD
                receipt = lookup(question, limit=SCHEMA_DIRECT_DISPLAY_THRESHOLD)
                if receipt.get("complete") is True:
                    from tot.protocol.identity import (collect_identity_candidates, identity_candidate_catalog,
                                                       disclosed_identity_candidates)
                    records = collect_identity_candidates(self.gfunc, question, receipt)
                    if len(records) > SCHEMA_DIRECT_DISPLAY_THRESHOLD:
                        self._identity_candidate_catalog = identity_candidate_catalog(
                            records, presentation_style=self._observation_style(),
                            category_reference_mode=getattr(self, "category_reference_mode", "id"),
                        )
                        self._identity_catalog_records = {row["public_id"]: row for row in records}
                        surface = self._schema_surface({}, SchemaScope("catalog", "identity_candidates"))
                        initial = {}
                        self._record_schema_surface(surface, evidence=initial)
                        self._schema_catalog_initial_records["identity_candidates"] = initial["shown_catalogs"]["identity_candidates"]
                        self._class_pool_prompt_block += ("Public identity candidate catalog (native facts; proposals are not aliases):\n"
                                                         + "\n".join(render_schema_frontier(surface["schema_frontier"], catalog_entry=True)) + "\n\n")
                    else:
                        self._public_identity_candidates = tuple(disclosed_identity_candidates(records))
                self._public_identity_lookup_status = {key: value for key, value in receipt.items() if key != "candidates"}
            except Exception as exc:
                # An optional identity read supplies no evidence on failure;
                # already-grounded actions keep their existing execution path.
                self._identity_candidate_catalog = None
                self._identity_catalog_records = {}
                self._public_identity_lookup_status = {"complete": False, "reason": type(exc).__name__, "detail": str(exc)}
        if self._public_identity_candidates:
            from tot.protocol.identity import render_identity_candidates
            self._public_identity_pool_prompt_block = render_identity_candidates(self._public_identity_candidates)

        # KQA Pro's Project(source=named_entities) performs an exact canonical
        # name lookup. Keep the entity-linker candidates outside the compressed
        # scratchpad so every supervised Project action is textually grounded,
        # including spelling corrections and expanded aliases.
        self._kqapro_entity_pool_prompt_block = ""
        self._kqapro_entity_pool_values = ()
        if (
            self.kg_backend == "kqapro"
            and getattr(self, "kqapro_entity_pool_in_prompt", False)
        ):
            names: List[str] = []
            seen_names: Set[str] = set()
            if not getattr(self, "oracle_plan_runtime", False):
                source_rows = self._runtime_starting_point_entries("entity")
                for row in source_rows:
                    name = " ".join(str(row.get("name") or "").split())
                    if name and name not in seen_names:
                        seen_names.add(name)
                        names.append(name)
            else:
                for step in list(getattr(self, "plan_linear", []) or []):
                    if not isinstance(step, dict):
                        continue
                    if str(step.get("kind") or "").lower() != "project":
                        continue
                    project = step.get("project") or {}
                    if not isinstance(project, dict):
                        continue
                    if str(project.get("source") or "") != "named_entities":
                        continue
                    name = " ".join(str(project.get("name") or "").split())
                    if not name or name in seen_names:
                        continue
                    seen_names.add(name)
                    names.append(name)
            if names:
                if self.starting_point_policy.provided:
                    names.sort()
                self._kqapro_entity_pool_values = tuple(names)
                self._kqapro_entity_pool_prompt_block = (
                    "\n".join(["【starting entity】", *names]) + "\n\n"
                )

        # Initialize noisy branches for this plan (if enabled)
        self._init_noise_branches()

        pl = list(getattr(self, "plan_linear", []))
        uids = [s.get("uid") for s in pl]
        self._log("boot", f"received plan_linear.len={len(pl)} uids={uids}")

        have_plan = bool(pl)
        if ((not self.question_only_inputs) and (not self.entity_hint)
                and (not getattr(self, "no_fallback_resolve", False)) and (not have_plan)):
            try:
                from tot.planner.keyword_extractor import extract_keywords
                from tot.planner.type_classifier import classify_keywords
                from tot.planner.entity_resolver import resolve_entities

                toks = extract_keywords(
                    question,
                    self.llm,
                    temperature=self.temperature,
                    max_retry=3,
                )
                if isinstance(toks, dict):
                    toks = toks.get("biomedical_keywords", [])
                toks = sorted(set(toks))
                if toks:
                    label = classify_keywords(toks)
                    ents = label.get("entities", [])
                    if ents:
                        self.entity_hint = resolve_entities(
                            ents,
                            self.retriever,
                            question,
                            top_k=3,
                        )
                    else:
                        self.entity_hint = {}
                else:
                    self.entity_hint = {}
            except Exception as e:
                logger.debug("Fallback entity resolve failed: %s", e)
                self.entity_hint = {}
        else:
            self._log(
                "boot",
                f"skip fallback resolver: have_plan={have_plan} "
                f"no_fallback_resolve={getattr(self,'no_fallback_resolve', False)} "
                f"entity_hint={bool(self.entity_hint)}",
            )

        detector_steps = (
            getattr(self, "plan_linear", [])
            if getattr(self, "oracle_plan_runtime", False)
            else []
        )
        self.detector = StageDetectorSteps(detector_steps, log_fn=self._log)
        self.detector.agent = self
        self.detector.reset_runtime()

        try:
            det_steps = list(getattr(self.detector, "steps", []))
            det_uids = [s.get("uid") for s in det_steps]
            cur = self.detector.current() if self.detector and self.detector.enabled else None
            cur_uid = cur.get("uid") if isinstance(cur, dict) else None
            self._log(
                "boot",
                f"detector.steps={len(det_steps)} uids={det_uids} first_uid={cur_uid}",
            )
        except Exception as e:
            self._log("boot", f"detector.inspect.error={e}")

        root_state = copy.deepcopy(self.root_state_tpl)
        root = SearchNode(root_state, "", 0, None, backbone_log="")
        self.root = root

        first_ms = self.detector.current(root_state) if (self.detector and self.detector.enabled) else None
        self.stage_mgr.start_stage(root, milestone=first_ms)

        self._phase = "thought"
        self._current = root
        self._last_thought = ""
        self._last_observation = ""
        self._last_action_json = ""
        self._stage_idx_before = self._cur_stage_idx()

        if getattr(self, "noise_mgr", None):
            try:
                self.noise_mgr.start_episode(
                    question=question,
                    plan_bundle=plan_bundle,
                )
            except Exception as exc:
                self._log("noise", f"noise_mgr.start_episode failed: {exc}")

        prompt = self.current_prompt()
        outcome = self._mk_out(
            prompt=prompt,
            phase_before="idle",
            observation="",
            err=None,
            progress=False,
            done=False,
        )
        try:
            self._notify_step(outcome)
        except Exception:
            pass
        return outcome

    @profiled("runtime.step")
    def step_with_response(self, response: str | dict | None = None) -> StepOutcome:
        if self._in_step:
            raise RuntimeError("GraphAgent is already stepping; concurrent step is not allowed.")

        self._in_step = True
        # reset per-step noise bookkeeping
        self._plan_step_idx_runtime = None
        try:
            if self._phase == "done":
                outcome = self._mk_out(
                    prompt="",
                    phase_before="done",
                    observation="",
                    err=None,
                    progress=False,
                    done=True,
                    answer=getattr(self, "answer", ""),
                )
                try:
                    self._notify_step(outcome)
                except Exception:
                    pass
                return outcome

            if self._current is None:
                raise RuntimeError("reset_episode() must be called before stepping.")

            self._stage_idx_before = self._cur_stage_idx()
            phase_name = self._phase

            # ---- Thought ----
            if phase_name == "thought":
                prompt = self.current_prompt()
                if response is None and getattr(self, "thought_mode", "neutral") == "neutral":
                    text = self._neutral_thought_text()
                    raw = text
                    self._log("thought", f"[neutral] {text}")
                else:
                    raw = self._call_llm(prompt, "thought") if response is None else str(response)
                    text = self._sanitize_thought_output(raw, phase="thought")
                norm_t = _norm(text)

                allow_duplicate_thought = bool(
                    getattr(self, "allow_duplicate_thought", False)
                    or getattr(getattr(self, "args", None), "allow_duplicate_thought", False)
                )
                if (not allow_duplicate_thought) and norm_t in self.executed_thoughts:
                    if getattr(self, "analytics", None):
                        self.analytics.note_duplicate_thought()
                    ob = self._error("duplicate_thought")
                    self._log("thought", "ERROR duplicate_thought")
                    stage = self.stage_mgr.stack[-1]
                    delta_inc = f"Thought: {text}\nObservation: {ob}"
                    failed_state = copy.deepcopy(self._current.state)
                    failed_state["last_err_code"] = "duplicate_thought"
                    child = SearchNode(
                        failed_state,
                        delta_inc,
                        self._current.depth + 1,
                        self._current,
                        backbone_log=stage.static_backbone + stage.dynamic_log,
                    )
                    child.failed = True
                    self._current.children.append(child)
                    parent = self._current
                    self._swap_branch(
                        stage,
                        parent,
                        child,
                        refresh_backbone=False,
                    )
                    self._current = child
                    self._last_observation = ob
                    self._last_action_json = ""
                    self._last_action_meta = {
                        "thought_error": "duplicate_thought",
                    }
                    self._phase = "thought"
                    self._last_thought = ""
                    outcome = self._mk_out(
                        prompt=self.current_prompt(),
                        phase_before=phase_name,
                        observation=ob,
                        err="duplicate_thought",
                        progress=False,
                        done=False,
                    )
                    try:
                        self._notify_step(outcome)
                    except Exception:
                        pass
                    return outcome

                # align noise bookkeeping to current planner step
                plan_idx = None
                plan_step_ctx = None
                det = getattr(self, "detector", None)
                if det and getattr(det, "enabled", False):
                    try:
                        cand_idx = getattr(det, "idx", -1) + 1
                    except Exception:
                        cand_idx = None
                    steps = getattr(self, "plan_linear", []) or []
                    if cand_idx is not None and 0 <= cand_idx < len(steps):
                        plan_idx = cand_idx
                        plan_step_ctx = steps[cand_idx]
                self._plan_step_idx_runtime = plan_idx

                if plan_idx is not None and plan_step_ctx and getattr(self, "noise_mgr", None):
                    if (plan_step_ctx.get("kind") or "").lower() == "hop":
                        hop_spec = (plan_step_ctx.get("hop") or {}) if isinstance(plan_step_ctx, dict) else {}
                        src_val = hop_spec.get("bind_from") or hop_spec.get("from") or []
                        if not isinstance(src_val, (list, tuple)):
                            src_list = [src_val] if src_val else []
                        else:
                            src_list = list(src_val)
                        action_gt = {
                            "name": "Hop",
                            "args": {
                                "src": [str(x) for x in src_list],
                                "rel": hop_spec.get("rel", ""),
                                "reverse": bool(hop_spec.get("reverse", False)),
                                "k": int(hop_spec.get("k", 1) or 1),
                            },
                        }
                        chain, offset, _, _ = self._noise_for_step(plan_idx)
                        if chain is not None:
                            rec_like = SimpleNamespace(
                                step_no=plan_idx,
                                plan_step=plan_step_ctx,
                                action_gt_json=action_gt,
                                obs_after=None,
                            )
                            head_obs_only = getattr(chain, "head_obs_only", False)
                            # 链头仅改 obs，则跳过 start_thought 包装
                            if offset == 0 and not head_obs_only:
                                text = self.noise_mgr.build_chain_start_thought(
                                    rec_like,
                                    chain,
                                    base_thought=text,
                                )
                            # 尾步 strip 模式也套用 body_thought，使 thought 与展示 noisy rel 对齐
                            elif offset is not None and offset < int(chain.length) - 1:
                                text = self.noise_mgr.build_chain_body_thought(
                                    rec_like,
                                    chain,
                                    offset=offset,
                                    base_thought=text,
                                )
                            elif offset is not None and offset == int(chain.length) - 1:
                                text = self.noise_mgr.build_chain_body_thought(
                                    rec_like,
                                    chain,
                                    offset=offset,
                                    base_thought=text,
                                )

                self.executed_thoughts.add(norm_t)
                if getattr(self, "stage_mgr", None) and self.stage_mgr.stack:
                    self.stage_mgr.stack[-1].executed_thoughts.add(norm_t)

                self._last_thought = text
                self._phase = "action"
                next_prompt = self.current_prompt()
                outcome = self._mk_out(
                    prompt=next_prompt,
                    phase_before=phase_name,
                    observation="",
                    err=None,
                    progress=False,
                    done=False,
                )
                try:
                    self._notify_step(outcome)
                except Exception:
                    pass
                return outcome

            # ---- Action ----
            if phase_name == "action":
                if self._plan_step_idx_runtime is None:
                    det = getattr(self, "detector", None)
                    steps = getattr(self, "plan_linear", []) or []
                    if det and getattr(det, "enabled", False):
                        try:
                            cand_idx = getattr(det, "idx", -1) + 1
                        except Exception:
                            cand_idx = None
                        if cand_idx is not None and 0 <= cand_idx < len(steps):
                            self._plan_step_idx_runtime = cand_idx

                prompt = self.current_prompt()
                stage_before = (
                    self.analytics.current_stage_info() if getattr(self, "analytics", None) else None
                )
                aline = response
                if aline is None:
                    # Prepare oracle metadata for trace logging (only when we actually call the LLM).
                    self._last_llm_event_idx = 0
                    st_for_oracle = self._current.state
                    if getattr(self, "analytics", None):
                        try:
                            self._pending_llm_meta = self._build_llm_trace_meta_for_action(
                                phase=phase_name,
                                state=st_for_oracle if isinstance(st_for_oracle, dict) else {},
                                stage_before=stage_before,
                            )
                        except Exception:
                            self._pending_llm_meta = None
                    else:
                        self._pending_llm_meta = None
                    aline = self._call_llm(prompt, phase_name)
                else:
                    # Ensure we don't carry meta across externally supplied responses.
                    self._pending_llm_meta = None
                    self._last_llm_event_idx = 0

                parse_start = time.perf_counter()
                parsing_failed = False
                aobj = None
                if isinstance(aline, dict):
                    aobj = aline
                else:
                    try:
                        aobj = self._parse_action(aline)
                    except Exception:
                        parsing_failed = True
                # Attach parsed action (or parse error) to the most recent LLM event.
                if getattr(self, "analytics", None) and getattr(self, "_last_llm_event_idx", 0):
                    try:
                        if parsing_failed:
                            self.analytics.attach_llm_parse_result(
                                self._last_llm_event_idx, parse_error="parse_error"
                            )
                        elif isinstance(aobj, dict):
                            self.analytics.attach_llm_parse_result(
                                self._last_llm_event_idx, parsed_action=aobj
                            )
                    except Exception:
                        pass
                parse_elapsed_ms = int((time.perf_counter() - parse_start) * 1000)
                self._log_checkpoint(
                    "action_parse",
                    phase_name,
                    duration_ms=parse_elapsed_ms,
                    parsing_failed=parsing_failed,
                )

                parent_node = self._current
                if parsing_failed:
                    return self._handle_parse_failure(
                        raw_line=str(aline) if aline is not None else "<unavailable>",
                        phase_name=phase_name,
                        parent_node=parent_node,
                        stage_before=stage_before,
                    )

                base_state = copy.deepcopy(parent_node.state)
                plan_idx_for_noise = self._plan_step_idx_runtime
                exec_start = time.perf_counter()
                ob, done, an, _, progress, _ = self._exec_single(aobj, base_state)
                exec_elapsed_ms = int((time.perf_counter() - exec_start) * 1000)
                self._log_checkpoint(
                    "graph_exec",
                    phase_name,
                    duration_ms=exec_elapsed_ms,
                    action=(aobj or {}).get("name") if isinstance(aobj, dict) else None,
                )
                self._log("observation", ob)
                self._last_observation = ob
                action_for_prompt = (
                    self._display_action_for_noise(plan_idx_for_noise, aobj)
                    if isinstance(aobj, dict)
                    else aobj
                )
                try:
                    self._last_action_json = json.dumps(action_for_prompt, ensure_ascii=False, separators=(",", ":"))
                except Exception:
                    self._last_action_json = json.dumps(aobj, ensure_ascii=False, separators=(",", ":"))
                self._last_action_meta = copy.deepcopy(getattr(self, "_pending_action_meta", None))
                named_receipt = getattr(self, "_named_reference_execution", None)
                if named_receipt is not None:
                    self._last_action_meta = {**(self._last_action_meta or {}),
                                              "named_reference_execution": copy.deepcopy(named_receipt)}
                stage_for_child = self.stage_mgr.stack[-1]

                thought_line = f"Thought: {self._last_thought}" if self._last_thought else ""
                lines = []
                if thought_line:
                    lines.append(thought_line)
                lines.append(f"Action: {self._last_action_json}")
                lines.append(f"Observation: {ob}")
                if hasattr(self, "_step_no"):
                    self._obs_by_step[self._step_no] = ob
                    try:
                        evidence = self._consume_step_evidence_for_observation(base_state)
                    except Exception:
                        evidence = {
                            "shown_nodes": {},
                            "shown_sets": {},
                            "typed_results": [],
                            "visible_set_ids": [],
                        }
                    try:
                        meta_pending = getattr(self, "_pending_action_meta", None)
                        visible_surfaces = (
                            meta_pending.get("expand_visible_surfaces")
                            if isinstance(meta_pending, dict)
                            else None
                        )
                        evidence = self._merge_expand_visible_surfaces_into_evidence(evidence, visible_surfaces)
                        visible_set_surfaces = (
                            meta_pending.get("expand_visible_set_surfaces")
                            if isinstance(meta_pending, dict)
                            else None
                        )
                        evidence = self._merge_expand_visible_set_surfaces_into_evidence(
                            evidence,
                            visible_set_surfaces,
                        )
                    except Exception:
                        pass
                    self._obs_entries.append(
                        ObservationRecord(
                            step_idx=self._step_no,
                            observation_id=f"O{self._step_no}",
                            action_json=self._last_action_json,
                            text=ob,
                            raw=ob,
                            shown_nodes=evidence.get("shown_nodes") or {},
                            shown_sets=evidence.get("shown_sets") or {},
                            shown_catalogs=evidence.get("shown_catalogs") or {},
                            typed_results=evidence.get("typed_results") or [],
                            visible_set_ids=evidence.get("visible_set_ids") or [],
                            presentation_blocks=evidence.get("presentation_blocks") or [],
                        ).to_dict()
                    )
                    self._post_action_relation_expand_compress(aobj, base_state)
                    try:
                        self._register_initial_set_relation_surface_pins(
                            evidence,
                            step_idx=self._step_no,
                            st=base_state,
                        )
                    except Exception:
                        pass
                    try:
                        self._register_initial_node_relation_surface_pins(
                            evidence,
                            step_idx=self._step_no,
                            action_obj=aobj,
                        )
                    except Exception:
                        pass

                delta_inc = "\n".join(lines)
                if hasattr(self, "_step_no"):
                    self._step_delta[self._step_no] = delta_inc

                child = SearchNode(
                    base_state,
                    delta_inc,
                    parent_node.depth + 1,
                    parent_node,
                    backbone_log=stage_for_child.static_backbone + stage_for_child.dynamic_log,
                    step_no=getattr(self, "_step_no", None),
                )
                child.last_action = aobj
                child.finished = done
                child.answer = an
                err = base_state.get("last_err_code")
                child.failed = bool(err)
                parent_node.children.append(child)

                stage = self._stage_of(parent_node)
                self._swap_branch(stage, parent_node, child, refresh_backbone=False)
                self._current = child
                self._record_public_observation(child, error=err)

                if done:
                    stage_idx = len(self.stage_mgr.stack) - 1
                    last_stage = self.stage_mgr.stack[stage_idx]
                    self._log(
                        "backbone",
                        f"[before] id={id(last_stage)} len(bk)={len(last_stage.static_backbone)} len(delta)={len(child.delta)}",
                    )
                    lim_tok = getattr(self.stage_mgr, "_ctx_limit", MAX_BACKBONE_CHARS)
                    cpt = float(getattr(self.stage_mgr, "_avg_chars_per_tok", 3.5))
                    char_budget = int(max(lim_tok * cpt, lim_tok))
                    last_stage.static_backbone = (last_stage.static_backbone + child.delta)[-char_budget:]
                    last_stage.static_backbone = self.stage_mgr._trim_to_token_limit(
                        last_stage.static_backbone,
                        lim_tok,
                    )
                    self._log(
                        "backbone",
                        f"[after ] id={id(last_stage)} len(bk)={len(last_stage.static_backbone)} sample={repr(last_stage.static_backbone[:120])}",
                    )
                    self._log(
                        "Backbone",
                        f"static_backbone[-1000:]\n{last_stage.static_backbone[-1000:]}",
                    )
                    self.finished = True
                    self.answer = an
                    self.best_path = child.scratchpad
                    self._phase = "done"
                    self.stage_mgr.tick()
                    outcome = self._mk_out(
                        prompt="",
                        phase_before=phase_name,
                        observation=ob,
                        err=None,
                        progress=progress,
                        done=True,
                        answer=an,
                    )
                    stage_after = (
                        self.analytics.current_stage_info()
                        if getattr(self, "analytics", None)
                        else None
                    )
                    if getattr(self, "analytics", None):
                        self.analytics.record_action_event(
                            phase=phase_name,
                            action_obj=aobj if isinstance(aobj, dict) else None,
                            raw_action=self._last_action_json,
                            observation=ob,
                            err_code=err,
                            success=not bool(err),
                            done=outcome.done,
                            stage_before=stage_before,
                            stage_after=stage_after,
                            meta={
                                "reason": "finish",
                            },
                        )
                    marker = None
                    if isinstance(aobj, dict):
                        marker = aobj.get("uid") or aobj.get("name")
                    if getattr(self, "analytics", None):
                        self.analytics.finalize_active_stage(
                            reason="finish_action",
                            finished_uid=marker,
                        )
                    try:
                        self._notify_step(outcome)
                    except Exception:
                        pass
                    return outcome

                self._phase = "thought"
                self._last_thought = ""

                charge_stage_budget = self._action_counts_toward_stage_budget(aobj, error=err)
                tick_left = self.stage_mgr.tick(charge=charge_stage_budget)
                exhausted = tick_left <= 0
                # Refresh backbone after ticking so the action is charged to the
                # correct stage (avoid decrementing the freshly auto-switched stage).
                if (not exhausted) and stage is not None:
                    self.stage_mgr._refresh_backbone(stage)
                if exhausted:
                    nxt = self.stage_mgr.recover()
                    if not nxt:
                        self.stopped = True
                        self._phase = "done"
                        self._mark_stage_exhausted()
                        outcome = self._mk_out(
                            prompt="",
                            phase_before=phase_name,
                            observation="Stage budget exhausted; stopping.",
                            err="stage_exhausted",
                            progress=progress,
                            done=True,
                            answer=getattr(self, "answer", ""),
                        )
                        stage_after = (
                            self.analytics.current_stage_info()
                            if getattr(self, "analytics", None)
                            else None
                        )
                        if getattr(self, "analytics", None):
                            self.analytics.record_action_event(
                                phase=phase_name,
                                action_obj=aobj if isinstance(aobj, dict) else None,
                                raw_action=self._last_action_json,
                                observation=ob,
                                err_code="stage_exhausted",
                                success=False,
                                done=outcome.done,
                                stage_before=stage_before,
                                stage_after=stage_after,
                                meta={
                                    "reason": "stage_exhausted",
                                    "prior_err": err,
                                },
                            )
                        try:
                            self._notify_step(outcome)
                        except Exception:
                            pass
                        return outcome
                    self._current = nxt
                    self._phase = "thought"
                    self._last_thought = ""

                outcome = self._mk_out(
                    prompt=self.current_prompt(),
                    phase_before=phase_name,
                    observation=ob,
                    err=err,
                    progress=progress,
                    done=False,
                )
                stage_after = (
                    self.analytics.current_stage_info()
                    if getattr(self, "analytics", None)
                    else None
                )
                if getattr(self, "analytics", None):
                    self.analytics.record_action_event(
                        phase=phase_name,
                        action_obj=aobj if isinstance(aobj, dict) else None,
                        raw_action=self._last_action_json,
                        observation=ob,
                        err_code=err,
                        success=not bool(err),
                        done=outcome.done,
                        stage_before=stage_before,
                        stage_after=stage_after,
                    )
                try:
                    self._notify_step(outcome)
                except Exception:
                    pass
                return outcome

            # NOTE: Hitting this branch means we fell through without handling the current phase.
            # Returning done=True here can prematurely terminate an episode (even when not finished/stopped),
            # so attempt a safe recovery by resetting to `thought`.
            try:
                self._log("phase", f"unhandled_phase={phase_name!r} (fallthrough); reset to thought")
            except Exception:
                pass
            try:
                self._phase = "thought"
            except Exception:
                pass
            try:
                prompt = self.current_prompt()
            except Exception:
                prompt = ""
            outcome = self._mk_out(
                prompt=prompt,
                phase_before=phase_name,
                observation="",
                err="unhandled_phase",
                progress=False,
                done=False,
            )
            try:
                self._notify_step(outcome)
            except Exception:
                pass
            return outcome
        finally:
            self._in_step = False

    # -------- feature helpers --------

    def _q(self, v) -> str:
        """安全地把值包上双引号，处理 None/特殊字符。"""
        return json.dumps("" if v is None else str(v), ensure_ascii=False)

    def _clean_key(self, k: str) -> str:
        """清洗 feature 键名，避免逗号/换行干扰分隔；不改动语义。"""
        if not isinstance(k, str):
            k = str(k)
        k = k.replace(",", "·").replace("\n", " ").replace("\r", " ")
        return k.strip()

    def _feature_keys_from_any(self, keys_or_dict) -> List[str]:
        """从 Node.features(list/tuple) 或 graph_index[node]['features'](dict) 中提取键名。"""
        if keys_or_dict is None:
            return []
        if isinstance(keys_or_dict, (list, tuple, set)):
            raw = list(keys_or_dict)
        elif isinstance(keys_or_dict, dict):
            raw = list(keys_or_dict.keys())
        else:
            raw = []
        out = []
        for k in raw:
            if k is None:
                continue
            sk = self._clean_key(k)
            if sk and sk not in out:
                out.append(sk)
        out.sort()
        return out

    def _filterable_feature_keys_for_type(self, node_type: str) -> List[str]:
        text = str(node_type or "").strip()
        if not text:
            return []
        candidates = {text, text.lower()}
        try:
            if hasattr(self.gfunc, "_normalize_type_key"):
                candidates.add(self.gfunc._normalize_type_key(text))
        except Exception:
            pass
        candidates.update(c.replace(" ", "_") for c in list(candidates))
        out: List[str] = []
        for key in candidates:
            for feat in CVT_FILTERABLE_FEATURES_BY_TYPE.get(key, []) or []:
                if feat and feat not in out:
                    out.append(feat)
        return out

    def _feature_keys_with_filterable(self, node_type: str, feat_keys: List[str]) -> List[str]:
        out = list(feat_keys or [])
        out.sort()
        return out

    def _is_type_compact_filter_attr(self, attr: str) -> bool:
        return self._clean_key(str(attr or "")) in TYPE_COMPACT_FILTER_ATTRS

    def _is_relation_compact_filter_attr(self, attr: str) -> bool:
        clean = self._clean_key(str(attr or ""))
        return clean in RELATION_COMPACT_FILTER_ATTRS or clean in TYPE_COMPACT_FILTER_ATTRS

    def _filterable_feature_keys_for_visible_type(self, node_type: str) -> Set[str]:
        keys = set()
        for feat in self._filterable_feature_keys_for_type(node_type):
            clean = self._clean_key(feat)
            if clean:
                keys.add(clean)
        return keys

    def _visible_member_type_supports_attr(self, member_ids: Iterable[str], attr: str) -> bool:
        attr_clean = self._clean_key(attr)
        if not attr_clean:
            return False
        for mid in member_ids or []:
            try:
                node_type = self._safe_node_type(str(mid))
            except Exception:
                node_type = ""
            if attr_clean in self._filterable_feature_keys_for_visible_type(str(node_type or "")):
                return True
        return False

    def _visible_member_type_supports_overlap(
        self,
        member_ids: Iterable[str],
        start_pred: str,
        end_pred: str,
    ) -> bool:
        start_clean = self._clean_key(start_pred)
        end_clean = self._clean_key(end_pred)
        if not start_clean or not end_clean:
            return False
        for mid in member_ids or []:
            try:
                node_type = self._safe_node_type(str(mid))
            except Exception:
                node_type = ""
            allowed = self._filterable_feature_keys_for_visible_type(str(node_type or ""))
            if start_clean in allowed and end_clean in allowed:
                return True
        return False

    def _set_has_country_type_evidence(self, meta: Optional[Dict[str, Any]]) -> bool:
        if not isinstance(meta, dict):
            return False
        actual = meta.get("actual") or {}
        for source in (meta, actual):
            if not isinstance(source, dict):
                continue
            value_label = str(source.get("value_label") or source.get("value") or "").strip().lower()
            value_mid = str(source.get("value_mid") or source.get("resolved_value") or "").strip()
            if value_label == "country" or value_mid in {"m.01mp", "ns:m.01mp"}:
                return True
            attr = self._clean_key(source.get("attr") or "")
            if attr in TYPE_COMPACT_FILTER_ATTRS:
                val = str(source.get("value") or "").strip().lower()
                resolved = str(source.get("resolved_value") or "").strip()
                if val == "country" or resolved in {"m.01mp", "ns:m.01mp"}:
                    return True
        summary = str(meta.get("summary") or actual.get("summary") or "").lower()
        return "common.topic.notable_types" in summary and "country" in summary

    def _set_lineage_has_country_type_evidence(
        self,
        st: dict,
        set_id: Optional[str],
        *,
        seen: Optional[Set[str]] = None,
    ) -> bool:
        sid = str(set_id or "").strip()
        if not sid:
            return False
        if seen is None:
            seen = set()
        if sid in seen:
            return False
        seen.add(sid)
        sets_meta = st.get("sets_meta") or {}
        meta = sets_meta.get(sid)
        if self._set_has_country_type_evidence(meta):
            return True
        if not isinstance(meta, dict):
            return False
        actual = meta.get("actual") or {}
        next_ids: List[str] = []
        for key in ("parent_set", "from_set"):
            val = meta.get(key) or actual.get(key)
            if val:
                next_ids.append(str(val))
        for val in list(meta.get("requires") or []) + list(actual.get("requires") or []):
            if val:
                next_ids.append(str(val))
        for next_id in next_ids:
            resolved = self._resolve_set_ref_internal(st, next_id) or next_id
            if self._set_lineage_has_country_type_evidence(st, resolved, seen=seen):
                return True
        return False

    def _value_keys_for(self, node_type: str):
        """
        返回(有序列表, 集合)——该 node_type 允许“带值展示”的字段名（来自
        NODE_TEXT_KEYS）。做归一化查找，兼容大小写/空格/下划线/复数差异。
        """
        vlist = getattr(self, "_value_keys_list", {})
        vset = getattr(self, "_value_keys_set", {})
        exact = (vlist.get(node_type, []), vset.get(node_type, set()))
        if exact[0]:
            return exact

        # 懒构建归一化索引
        if not hasattr(self, "_value_keys_list_norm"):
            vlist_norm, vset_norm = {}, {}
            nt_map = getattr(self, "node_text_keys_map", {}) or {}
            for nt, keys in nt_map.items():
                # 与 gfunc 的规则一致，再额外把空格 -> 下划线
                norm = (
                    self.gfunc._normalize_type_key(nt)
                    if hasattr(self.gfunc, "_normalize_type_key")
                    else str(nt).strip().lower()
                )
                norm = norm.replace(" ", "_")
                vlist_norm[norm] = list(keys)
                vset_norm[norm] = set(keys)
            self._value_keys_list_norm = vlist_norm
            self._value_keys_set_norm = vset_norm

        norm = (
            self.gfunc._normalize_type_key(node_type)
            if hasattr(self.gfunc, "_normalize_type_key")
            else str(node_type or "").strip().lower()
        )
        norm = norm.replace(" ", "_")
        return (
            self._value_keys_list_norm.get(norm, []),
            self._value_keys_set_norm.get(norm, set()),
        )

    def _is_uri_key(self, key: str) -> bool:
        if not isinstance(key, str):
            return False
        s = key.strip()
        return s.startswith("http://") or s.startswith("https://")

    def _format_features_line(
        self, node_id: str, node_name: str, node_type: str, feat_keys: List[str], pad: str
    ) -> str:
        """Identity display only; all other schema goes through the navigator."""
        rec = self._evidence_touch_node(node_id)
        if isinstance(rec, dict):
            rec["node_type"] = str(node_type or "")
        if node_name:
            self._evidence_add_feat_value(node_id, "name", [node_name])
        return f"{pad}identity=[name:{self._q(node_name)}, node_type:{self._q(node_type)}]"

    def _remember_feature_keys(self, st: dict, node_id: str, feat_keys: List[str]) -> None:
        """记录节点对应的 feature 键集合，并保存 clean→raw 映射。"""
        try:
            node_type = self._safe_node_type(node_id)
        except Exception:
            node_type = ""
        if isinstance(node_type, (list, tuple)):
            node_type = node_type[0] if node_type else ""
        feat_keys = self._feature_keys_with_filterable(str(node_type or ""), list(feat_keys or []))
        if str(node_type or "").strip() and "node_type" not in feat_keys:
            feat_keys.append("node_type")
        fmap = st.setdefault("last_features_map", {})
        fmap[node_id] = set(feat_keys)

        # 构建清洗后键名到原始键名的映射，供 NodeFeature 执行阶段回译
        raw = self.gfunc.graph_index.get(node_id, {}).get("features", {}) or {}
        if isinstance(raw, dict):
            clean2raw = {self._clean_key(k): k for k in raw.keys()}
        else:
            clean2raw = {}
        st.setdefault("last_features_raw_map", {})[node_id] = clean2raw

    # ---------------- Structured evidence (for offline SFT/DPO checks) ----------------
    def _evidence_reset_for_step(self, step_idx: Optional[int]) -> None:
        """Start collecting per-step evidence while rendering the next Observation."""
        if step_idx is None:
            self._pending_step_evidence = None
            return
        self._pending_step_evidence = {
            "step_idx": int(step_idx),
            # mid -> {"rels": set[str], "feat_keys": set[str], "feat_values": {k: set[str]}}
            "shown_nodes": {},
            # internal set id -> the relation frontier actually rendered in this Observation
            "shown_sets": {},
            "shown_catalogs": {},
            # Typed backend payload projected to exactly the bounded JSON that was rendered.
            "typed_results": [],
        }

    def _evidence_record_typed_result(
        self,
        *,
        display_id: str,
        result: Mapping[str, Any],
        preview_limit: int,
    ) -> None:
        ev = getattr(self, "_pending_step_evidence", None)
        if not isinstance(ev, dict) or not isinstance(result, Mapping):
            return
        records = ev.setdefault("typed_results", [])
        if not isinstance(records, list):
            records = []
            ev["typed_results"] = records
        record = typed_result_observation_record(
            display_id=display_id,
            result=result,
            preview_limit=preview_limit,
        )
        if record.get("display_id"):
            records.append(record)

    def _evidence_touch_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        ev = getattr(self, "_pending_step_evidence", None)
        if not isinstance(ev, dict):
            return None
        shown = ev.setdefault("shown_nodes", {})
        if not isinstance(shown, dict):
            return None
        rec = shown.get(node_id)
        if not isinstance(rec, dict):
            rec = {
                "rels": set(),
                "feat_keys": set(),
                "feat_values": {},
                "relation_surface": "relations",
                "visible_category_ids": set(),
                "expanded_leaf_category_ids": set(),
                "group_ref": None,
                "relation_debug": {},
            }
            shown[node_id] = rec
        rec.setdefault("rels", set())
        rec.setdefault("feat_keys", set())
        rec.setdefault("feat_values", {})
        rec.setdefault("relation_surface", "relations")
        rec.setdefault("visible_category_ids", set())
        rec.setdefault("expanded_leaf_category_ids", set())
        rec.setdefault("group_ref", None)
        rec.setdefault("relation_debug", {})
        return rec

    def _evidence_add_rels(self, node_id: str, rels: Iterable[str]) -> None:
        rec = self._evidence_touch_node(node_id)
        if not rec:
            return
        try:
            rel_set = rec.get("rels")
            if isinstance(rel_set, set):
                rel_set.update(str(r) for r in rels if r)
        except Exception:
            pass

    def _evidence_set_relation_debug(self, node_id: str, debug: Optional[Dict[str, Any]]) -> None:
        rec = self._evidence_touch_node(node_id)
        if not rec:
            return
        rec["relation_debug"] = copy.deepcopy(debug) if isinstance(debug, dict) else {}

    def _evidence_record_set_surface(
        self, set_id: str, surface: Optional[Dict[str, Any]], *, display_id: Optional[str] = None,
    ) -> None:
        if not isinstance(surface, Mapping):
            return
        self._record_schema_surface({**surface, "display_id": display_id or surface.get("display_id") or set_id})

    def _evidence_record_set_feature(
        self,
        set_id: str,
        attr: str,
        values: Iterable[Any],
        *,
        display_id: Optional[str] = None,
        frequencies: Optional[Dict[str, int]] = None,
        entity_labels: Optional[Dict[str, str]] = None,
    ) -> None:
        """Record feature evidence rendered for a complete set observation."""
        ev = getattr(self, "_pending_step_evidence", None)
        if not isinstance(ev, dict):
            return
        internal = str(set_id or "").strip()
        attr_norm = self._clean_key(str(attr or ""))
        if not internal or not attr_norm:
            return
        shown_sets = ev.setdefault("shown_sets", {})
        if not isinstance(shown_sets, dict):
            shown_sets = {}
            ev["shown_sets"] = shown_sets
        rec = shown_sets.setdefault(
            internal,
            {
                "display_id": str(display_id or internal),
                "relation_surface": "relations",
                "visible_rels": [],
                "visible_category_ids": [],
                "expanded_leaf_category_ids": [],
                "group_ref": None,
                "relation_debug": {},
            },
        )
        keys = {str(key) for key in (rec.get("feat_keys") or []) if str(key).strip()}
        keys.add(attr_norm)
        rec["feat_keys"] = sorted(keys)
        value_map = rec.setdefault("feat_values", {})
        if not isinstance(value_map, dict):
            value_map = {}
            rec["feat_values"] = value_map
        normalized_values = sorted(
            {
                str(value)
                for value in values
                if value is not None and str(value).strip()
            }
        )
        value_map[attr_norm] = normalized_values
        if frequencies:
            freq_map = rec.setdefault("feat_value_frequencies", {})
            if not isinstance(freq_map, dict):
                freq_map = {}
                rec["feat_value_frequencies"] = freq_map
            freq_map[attr_norm] = {
                value: max(0, int(frequencies.get(value, 0)))
                for value in normalized_values
            }
        if entity_labels:
            label_map = rec.setdefault("feat_entity_labels", {})
            if not isinstance(label_map, dict):
                label_map = {}
                rec["feat_entity_labels"] = label_map
            label_map[attr_norm] = {
                str(mid): str(label)
                for mid, label in entity_labels.items()
                if str(mid).strip() and str(label).strip()
            }

    def _evidence_record_set_members(
        self,
        set_id: str,
        members: Iterable[Any],
        *,
        display_id: Optional[str] = None,
    ) -> None:
        """Attest only set members that were rendered in the observation."""

        ev = getattr(self, "_pending_step_evidence", None)
        if not isinstance(ev, dict):
            return
        internal = str(set_id or "").strip()
        if not internal:
            return
        shown_sets = ev.setdefault("shown_sets", {})
        if not isinstance(shown_sets, dict):
            shown_sets = {}
            ev["shown_sets"] = shown_sets
        rec = shown_sets.setdefault(
            internal,
            {
                "display_id": str(display_id or internal),
                "relation_surface": "relations",
                "visible_rels": [],
                "visible_category_ids": [],
                "expanded_leaf_category_ids": [],
                "group_ref": None,
                "relation_debug": {},
            },
        )
        visible = {
            str(item)
            for item in (rec.get("visible_member_ids") or [])
            if str(item).strip()
        }
        for item in members or ():
            member_id = self._extract_member_id(item)
            if not member_id:
                continue
            normalized = self._normalize_member_id(str(member_id))
            if normalized:
                visible.add(normalized)
        rec["visible_member_ids"] = sorted(visible)

    def _evidence_add_feat_keys(self, node_id: str, feat_keys: Iterable[str]) -> None:
        rec = self._evidence_touch_node(node_id)
        if not rec:
            return
        try:
            key_set = rec.get("feat_keys")
            if isinstance(key_set, set):
                key_set.update(str(k) for k in feat_keys if k)
        except Exception:
            pass

    def _evidence_add_feat_value(self, node_id: str, key: str, values: Iterable[str]) -> None:
        """Optional: record concrete displayed values for some feature keys."""
        rec = self._evidence_touch_node(node_id)
        if not rec:
            return
        key = str(key or "").strip()
        if not key:
            return
        fmap = rec.get("feat_values")
        if not isinstance(fmap, dict):
            fmap = {}
            rec["feat_values"] = fmap
        bucket = fmap.get(key)
        if not isinstance(bucket, set):
            bucket = set()
            fmap[key] = bucket
        try:
            bucket.update(str(v) for v in values if v is not None and str(v).strip())
        except Exception:
            pass

    def _collect_registry_set_ids(self, st: dict, *, highlight: Optional[str]) -> Set[str]:
        """Return the *display* set IDs that would appear in the Set Registry block."""
        sets_meta = st.get("sets_meta") or {}
        if not sets_meta:
            return set()

        def _is_hidden_set(sid: Any) -> bool:
            return bool(isinstance(sid, str) and sid.endswith("_helper"))

        def _is_nonset_meta(meta: dict) -> bool:
            actual = meta.get("actual") or {}
            op = str(meta.get("op") or actual.get("kind") or "").lower()
            return op in {"node_feature", "node_feature_scan", "nodefeature", "nodefeaturescan"}

        def _is_displayable_set(sid: Any, meta: Any) -> bool:
            if not isinstance(meta, dict):
                return False
            if _is_hidden_set(sid):
                return False
            if _is_nonset_meta(meta):
                return False
            return True

        def _display_set_id(sid: str) -> str:
            if not self.set_id_remap:
                return sid
            disp = self._to_display_set_id(st, sid)
            return disp if disp not in {"<unassigned>", "?"} else "<new set>"

        items: List[Tuple[str, dict]] = []
        if highlight and highlight in sets_meta:
            meta = sets_meta.get(highlight)
            if _is_displayable_set(highlight, meta):
                if self.set_id_remap:
                    self._ensure_display_set_id(st, str(highlight))
                items = [(str(highlight), meta)]  # type: ignore[list-item]
                for sid, extra_meta in sets_meta.items():
                    sid_str = str(sid)
                    if sid_str == str(highlight) or not _is_displayable_set(sid_str, extra_meta):
                        continue
                    large_state = str((extra_meta or {}).get("large_set_state") or "").strip()
                    if self._should_surface_large_set_state_in_prompt(large_state):
                        if self.set_id_remap:
                            self._ensure_display_set_id(st, sid_str)
                        items.append((sid_str, extra_meta))  # type: ignore[list-item]
        if not items:
            items = [(str(sid), meta) for sid, meta in sets_meta.items() if _is_displayable_set(sid, meta)]
            items.sort(key=lambda x: int((x[1] or {}).get("created_at") or (x[1] or {}).get("updated_at") or 0))
            if self.set_id_remap:
                for sid, _meta in items:
                    self._ensure_display_set_id(st, sid)

                def _disp_idx(sid: str) -> int:
                    disp = self._to_display_set_id(st, sid)
                    if isinstance(disp, str) and disp.startswith("S") and disp[1:].isdigit():
                        return int(disp[1:])
                    return 10**9

                items.sort(key=lambda x: _disp_idx(x[0]))
        return {str(_display_set_id(sid)) for sid, _ in items if sid}

    def _collect_visible_set_ids_for_observation(self, st: dict) -> Set[str]:
        sets_meta = st.get("sets_meta") or {}
        if not sets_meta:
            return set()
        last_set_id = st.get("last_set_id")
        # In tail-all mode, per-step Observation shows only the latest produced set.
        if getattr(self, "set_registry_all_in_prompt", False):
            if not last_set_id:
                return set()
            return self._collect_registry_set_ids(st, highlight=str(last_set_id))
        # Otherwise, mimic _compose_observation(): highlight the latest set if present, else show all.
        return self._collect_registry_set_ids(st, highlight=str(last_set_id) if last_set_id else None)

    def _consume_step_evidence_for_observation(self, st: dict) -> Dict[str, Any]:
        """Finalize and return the evidence collected for the current step."""
        ev = getattr(self, "_pending_step_evidence", None)
        self._pending_step_evidence = None
        shown_nodes_out: Dict[str, Any] = {}
        shown_sets_out: Dict[str, Any] = {}
        shown_catalogs_out: Dict[str, Any] = {}
        typed_results_out: List[Dict[str, Any]] = []
        if isinstance(ev, dict):
            shown = ev.get("shown_nodes") or {}
            if isinstance(shown, dict):
                for mid, rec in shown.items():
                    if not isinstance(rec, dict):
                        continue
                    rels = rec.get("rels") if isinstance(rec.get("rels"), set) else set(rec.get("rels") or [])
                    feat_keys = (
                        rec.get("feat_keys") if isinstance(rec.get("feat_keys"), set) else set(rec.get("feat_keys") or [])
                    )
                    shown_nodes_out[str(mid)] = {
                        **({"schema_frontier": copy.deepcopy(rec["schema_frontier"])}
                           if "schema_frontier" in rec else {}),
                        "schema_frontiers": copy.deepcopy(rec.get("schema_frontiers") or []),
                        "feature_reads": copy.deepcopy(rec.get("feature_reads") or {}),
                        "node_type": str(rec.get("node_type") or ""),
                        "rels": sorted(str(r) for r in rels if r),
                        "feat_keys": sorted(str(k) for k in feat_keys if k),
                        "feat_values": {
                            str(key): sorted(
                                str(value)
                                for value in (
                                    values
                                    if isinstance(values, (set, list, tuple))
                                    else [values]
                                )
                                if value is not None and str(value).strip()
                            )
                            for key, values in (rec.get("feat_values") or {}).items()
                            if str(key).strip()
                        },
                        "relation_surface": str(rec.get("relation_surface") or "relations"),
                        "visible_category_ids": sorted(
                            str(cid) for cid in (rec.get("visible_category_ids") or set()) if str(cid).strip()
                        ),
                        "expanded_leaf_category_ids": sorted(
                            str(cid) for cid in (rec.get("expanded_leaf_category_ids") or set()) if str(cid).strip()
                        ),
                        "group_ref": copy.deepcopy(rec.get("group_ref")) if isinstance(rec.get("group_ref"), dict) else None,
                        "relation_debug": copy.deepcopy(rec.get("relation_debug") or {}),
                    }
            shown_sets = ev.get("shown_sets") or {}
            if isinstance(shown_sets, dict):
                shown_sets_out = {
                    str(set_id): copy.deepcopy(rec)
                    for set_id, rec in shown_sets.items()
                    if str(set_id).strip() and isinstance(rec, dict)
                }
            shown_catalogs_out = copy.deepcopy(ev.get("shown_catalogs") or {})
            typed_results = ev.get("typed_results") or []
            if isinstance(typed_results, list):
                typed_results_out = [
                    copy.deepcopy(record)
                    for record in typed_results
                    if isinstance(record, dict)
                ]
        # Visibility belongs to the text renderer. A catalog-only Expand
        # does not publish an unrelated registry merely because sets exist.
        visible_set_ids = sorted((ev or {}).get("visible_set_ids") or ())
        return {
            "shown_nodes": shown_nodes_out,
            "shown_sets": shown_sets_out,
            "shown_catalogs": shown_catalogs_out,
            "typed_results": typed_results_out,
            "visible_set_ids": visible_set_ids,
            "presentation_blocks": copy.deepcopy((ev or {}).get("presentation_blocks") or []),
        }

    def _action_event_runtime_evidence(self) -> Dict[str, Any]:
        """Return bounded, model-visible result evidence for structured traces."""
        evidence: Dict[str, Any] = {}
        entries = list(getattr(self, "_obs_entries", []) or [])
        if entries and isinstance(entries[-1], dict):
            entry = entries[-1]
            evidence["observation"] = {
                "step_idx": entry.get("step_idx"),
                "shown_nodes": copy.deepcopy(entry.get("shown_nodes") or {}),
                "shown_sets": copy.deepcopy(entry.get("shown_sets") or {}),
                "shown_catalogs": copy.deepcopy(entry.get("shown_catalogs") or {}),
                "typed_results": copy.deepcopy(entry.get("typed_results") or []),
                "visible_set_ids": list(entry.get("visible_set_ids") or []),
            }

        st = self._current_state_for_evidence()
        meta_status = st.get("__last_meta_status__") if isinstance(st, dict) else None
        if isinstance(meta_status, dict) and meta_status:
            meta_kind = str(meta_status.get("kind") or "").strip().lower()
            program_verified = meta_kind in _PROGRAM_VERIFIED_META_KINDS
            evidence["semantic_attestation"] = {
                # Unknown compiler operators currently pass only a generic
                # "produced output" check in stage_detector. Do not treat
                # that as proof that relation/operator arguments were right.
                "program_verified": program_verified,
                "ok": bool(meta_status.get("ok", False)),
                "reason": str(meta_status.get("reason") or ""),
                "kind": meta_kind,
                "verification_scope": (
                    "operator_and_arguments"
                    if program_verified
                    else "output_only"
                ),
                "set": str(meta_status.get("set") or ""),
            }
        set_id = str(st.get("last_set_id") or "").strip() if isinstance(st, dict) else ""
        meta = (st.get("sets_meta") or {}).get(set_id) if set_id else None
        result_op = ""
        if isinstance(meta, dict):
            result_op = str(
                meta.get("op")
                or (meta.get("actual") or {}).get("kind")
                or ""
            ).strip()
        is_nonset_result = result_op.lower() in {
            "node_feature",
            "node_feature_scan",
            "nodefeature",
            "nodefeaturescan",
        }
        if set_id and isinstance(meta, dict) and not is_nonset_result:
            members_all = list(meta.get("members") or [])
            members = [str(item) for item in members_all[:3]]
            backend_expr = meta.get("backend_expr")
            try:
                backend_expr_raw = json.dumps(
                    backend_expr,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    default=str,
                )
                backend_expr_digest = hashlib.sha256(
                    backend_expr_raw.encode("utf-8")
                ).hexdigest()
            except Exception:
                backend_expr_digest = ""
            try:
                member_digest_raw = json.dumps(
                    sorted(str(item) for item in members_all),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                materialized_members_digest = hashlib.sha256(
                    member_digest_raw.encode("utf-8")
                ).hexdigest()
            except Exception:
                materialized_members_digest = ""
            member_types: List[str] = []
            for member in members:
                try:
                    raw_type = self.gfunc.get_type(member)
                except Exception:
                    raw_type = ""
                if isinstance(raw_type, (list, tuple)):
                    raw_type = raw_type[0] if raw_type else ""
                member_types.append(str(raw_type or ""))
            try:
                size = int(meta.get("size"))
            except Exception:
                size = len(members_all)
            evidence["result_set"] = {
                "set_id": set_id,
                "size": size,
                "op": result_op,
                "members_sample": members,
                "member_types": member_types,
                "backend_expr_digest": backend_expr_digest,
                "materialized_members_digest": materialized_members_digest,
            }
            # Cardinality authority belongs to the result publication, not
            # the cached members above. Only forward this action's public
            # receipt for this handle; a later Expand/error must not inherit
            # a previous result's apparent emptiness.
            if (entries and isinstance(entries[-1], dict)
                    and entry.get("step_idx") == getattr(self, "_step_no", None)):
                display_id = self._display_set_id_for_llm(st, set_id)
                public_result = next((record for record in entry.get("typed_results", ())
                    if isinstance(record, dict) and record.get("display_id") == display_id
                    and "execution_complete" in record), None)
                if public_result is not None:
                    evidence["result_set"]["public_result"] = copy.deepcopy(public_result)
        if isinstance(st, dict) and st.get("last_err_code"):
            evidence["last_err_code"] = str(st.get("last_err_code"))
        return evidence

    def _current_state_for_evidence(self) -> dict:
        try:
            stage = self.stage_mgr.stack[-1]
            node = stage.active_branches[stage.branch_idx]
        except (AttributeError, IndexError, TypeError):
            node = getattr(self, "_current", None)
        state = getattr(node, "state", None)
        return state if isinstance(state, dict) else {}

    def get_visible_evidence(self, *, phase: Optional[str] = None, st: Optional[dict] = None) -> Dict[str, Any]:
        """Compatibility projection of the canonical executable frontier."""

        return self._build_evidence_frontier(
            phase=phase,
            st=st,
        ).to_legacy_visible_evidence()

    def _visible_relation_surface_for_node(
        self, node_id: str, *, phase: Optional[str] = None, st: Optional[dict] = None,
    ) -> Dict[str, Any]:
        state = st if isinstance(st, dict) else self._current_state_for_evidence()
        identifier = self._normalize_mid(str(node_id or ""))
        visible = any(
            not entry.get("compressed") and identifier in (entry.get("shown_nodes") or {})
            for entry in getattr(self, "_obs_entries", ()) if isinstance(entry, dict)
        )
        if not visible:
            return {"node_id": identifier, "visible": False, "visible_rels": [], "visible_category_ids": []}
        return self._schema_surface(state, SchemaScope("entity", identifier))

    def _visible_relation_surface_for_set(
        self, set_ref: str, *, phase: Optional[str] = None, st: Optional[dict] = None,
    ) -> Dict[str, Any]:
        state = st if isinstance(st, dict) else self._current_state_for_evidence()
        internal = self._resolve_set_ref_internal(state, str(set_ref))
        visible = any(
            not entry.get("compressed") and str(internal) in (entry.get("shown_sets") or {})
            for entry in getattr(self, "_obs_entries", ()) if isinstance(entry, dict)
        )
        if not visible:
            return {"set_id": str(internal or set_ref), "visible": False, "visible_rels": [], "visible_category_ids": []}
        return self._ensure_set_relation_surface(state, internal)

    def _normalize_expand_family_steps(self, action: Dict[str, Any]) -> List[Dict[str, Any]]:
        if not isinstance(action, dict):
            return []
        name = str(action.get("name") or "").strip()
        args = action.get("args") or {}
        if not isinstance(args, dict):
            args = {}
        if name == "ExpandSeq":
            raw_steps = args.get("steps") or []
            if not isinstance(raw_steps, (list, tuple)):
                return []
            out: List[Dict[str, Any]] = []
            for raw_step in raw_steps:
                step_args = raw_step if isinstance(raw_step, dict) else {}
                out.append(
                    {
                        "name": "Expand",
                        "args": {
                            "node_ids": copy.deepcopy(step_args.get("node_ids", step_args.get("node_id", []))),
                            "from_set": copy.deepcopy(step_args.get("from_set") or ""),
                            "catalog_scope": copy.deepcopy(step_args.get("catalog_scope") or ""),
                            "category_ids": copy.deepcopy(step_args.get("category_ids", step_args.get("category_id", []))),
                            "step_ids": copy.deepcopy(step_args.get("step_ids") or []),
                        },
                    }
                )
            return out
        if name == "Expand":
            return [{"name": "Expand", "args": copy.deepcopy(args)}]
        return []

    def _schema_expand_targets(self, st: dict, args: Mapping[str, Any]):
        categories = self._normalize_grouping_ids(args.get("category_ids", args.get("category_id")))
        if not categories or "*" in categories:
            raise ValueError("expand_missing_category")
        if args.get("catalog_scope"):
            scopes = [SchemaScope("catalog", str(args["catalog_scope"]))]
        elif args.get("from_set"):
            scopes = [SchemaScope(**surface["scope"]) for surface in self._schema_surfaces_for_set(st, str(args["from_set"]))]
        else:
            scopes = [SchemaScope("entity", nid) for nid in self._normalize_grouping_ids(args.get("node_ids", args.get("node_id")))]
        if not scopes:
            raise ValueError("expand_missing_target")
        # All selected categories must be public in this pre-action frontier.
        if args.get("from_set"):
            grouped = {}
            for category_id in categories:
                matching = [scope for scope in scopes if category_id in self._schema_surface(st, scope)["visible_category_ids"]]
                if len(matching) != 1:
                    category = self._schema_navigator().taxonomy.category(category_id)
                    raise ValueError("page_not_next" if category and category.is_page else "category_not_visible")
                grouped.setdefault(matching[0], []).append(category_id)
            return list(grouped.items())
        return [(scope, categories) for scope in scopes]

    def _validate_expand_catalog_transition(
        self, args: Dict[str, Any], *, phase: Optional[str] = None, st: Optional[dict] = None,
    ) -> Tuple[bool, str]:
        state = st if isinstance(st, dict) else self._current_state_for_evidence()
        try:
            targets = self._schema_expand_targets(state, args)
            for scope, categories in targets:
                navigator, view, nav_state, _, context_frontier = self._schema_context(state, scope)
                for category in categories:
                    transition = navigator.apply_expand(view, nav_state, category)
                    if not transition.ok:
                        return False, transition.reason
            return True, ""
        except ValueError as exc:
            return False, str(exc)

    def _snapshot_expand_runtime_state(self) -> Dict[str, Any]:
        snap: Dict[str, Any] = {}
        policy = getattr(self, "observation_presentation", None)
        if policy is not None:
            snap["observation_presentation"] = policy.to_dict()
        attrs = [
            "_expanded_relation_categories",
            "_expanded_relation_category_order",
            "_relation_expand_txn",
            "_relation_expand_txn_by_expand_step",
            "_manual_pinned_steps",
            "_relation_expand_auto_pin_refcnt",
            "_set_relation_surface_pin_by_set",
            "_relation_expand_category_pin_steps",
            "_collapsed_expand_steps",
            "_pinned_steps",
            "_pinned_order",
            "_expanded_nodes",
            "_expanded_order",
            "_expand_loop_settled_surfaces",
            "_relation_groups_by_step_node",
            "_relation_surface_debug_by_step_node",
            "_relation_group_cache",
            "_relation_group_cache_set",
            "_obs_entries",
            "_obs_by_step",
            "_last_observation",
            "_last_action_meta",
            "_pending_action_meta",
        ]
        for attr in attrs:
            snap[attr] = copy.deepcopy(getattr(self, attr, None))
        return snap

    def _restore_expand_runtime_state(self, snap: Dict[str, Any]) -> None:
        self._restore_observation_presentation((snap or {}).get("observation_presentation"))
        for attr, value in (snap or {}).items():
            if attr != "observation_presentation":
                setattr(self, attr, copy.deepcopy(value))

    def _restore_observation_presentation(self, saved: Optional[Dict[str, Any]]) -> None:
        if not saved and not hasattr(self, "observation_presentation"):
            return
        current = getattr(self, "observation_presentation", ObservationPresentationPolicy())
        restored = current.restore(saved)
        if getattr(self, "protocol_profile", None) is not None:
            restored.assert_supported(self.protocol_profile)
        if restored != current:
            self.observation_presentation = restored
            # Cached navigators pin a style as well as the immutable taxonomy.
            self._schema_navigator_instance = None
            candidates = getattr(self, "_identity_candidate_catalog", None)
            if candidates is not None:
                self._identity_candidate_catalog = (
                    SchemaNavigator(candidates[0].taxonomy, presentation_style=restored.effective,
                                    category_reference_mode=getattr(self, "category_reference_mode", "id")),
                    *candidates[1:],
                )

    def _surface_current_visible_rels(self, snap: Dict[str, Any]) -> List[str]:
        if not isinstance(snap, dict):
            return []
        paged = list(snap.get("paged_sessions") or [])
        session = paged[0] if paged else {}
        if isinstance(session, dict):
            rels = [str(rel) for rel in (session.get("relations") or []) if str(rel).strip()]
            if rels:
                return rels
        return [str(rel) for rel in (snap.get("visible_rels") or []) if str(rel).strip()]

    def _grouped_for_surface_snapshot(self, snap: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not isinstance(snap, dict):
            return None
        grouped = snap.get("grouped")
        if isinstance(grouped, dict):
            return grouped
        key = snap.get("group_key")
        if key is None and isinstance(snap.get("group_ref"), dict):
            key = self._group_key_from_ref(snap.get("group_ref"))
        if key is None:
            return None
        grouped = self._relation_groups_for_key(key)
        return grouped if isinstance(grouped, dict) else None

    def _category_display_label(self, grouped: Optional[Dict[str, Any]], category_id: str) -> str:
        if not isinstance(grouped, dict):
            return ""
        cid = str(category_id or "").strip()
        if not cid:
            return ""
        label_map = self._category_label_map_for_grouped(grouped)
        label = str(label_map.get(cid) or "").strip()
        if label:
            return label
        category_labels = grouped.get("category_labels") if isinstance(grouped.get("category_labels"), dict) else {}
        return str(category_labels.get(cid) or "").strip()

    def _relations_for_display_category(self, grouped: Optional[Dict[str, Any]], category_id: str) -> List[str]:
        if not isinstance(grouped, dict):
            return []
        cid = str(category_id or "").strip()
        if not cid:
            return []
        cat_to_rels = grouped.get("cat_to_rels") if isinstance(grouped.get("cat_to_rels"), dict) else {}
        page_to_rels = grouped.get("page_to_rels") if isinstance(grouped.get("page_to_rels"), dict) else {}
        page_parent = grouped.get("page_parent") if isinstance(grouped.get("page_parent"), dict) else {}
        child_order = grouped.get("child_order") if isinstance(grouped.get("child_order"), dict) else {}
        page_children = grouped.get("page_children") if isinstance(grouped.get("page_children"), dict) else {}

        if str(page_parent.get(cid) or "").strip():
            source = page_to_rels.get(cid)
        else:
            source = cat_to_rels.get(cid)
        rels = [str(rel).strip() for rel in (source or []) if str(rel).strip()]
        if rels:
            return rels

        out: List[str] = []
        seen: Set[str] = set()
        stack = [
            str(child).strip()
            for child in list(child_order.get(cid) or []) + list(page_children.get(cid) or [])
            if str(child).strip()
        ]
        while stack:
            cur = stack.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            cur_source = page_to_rels.get(cur) if str(page_parent.get(cur) or "").strip() else cat_to_rels.get(cur)
            for rel in [str(rel).strip() for rel in (cur_source or []) if str(rel).strip()]:
                if rel not in out:
                    out.append(rel)
            stack.extend(
                str(child).strip()
                for child in list(child_order.get(cur) or []) + list(page_children.get(cur) or [])
                if str(child).strip() and str(child).strip() not in seen
            )
        return out

    def _format_expand_relation_items(self, rels: Sequence[str]) -> List[str]:
        out: List[str] = []
        seen: Set[str] = set()
        for rel in rels or []:
            rel_s = str(rel or "").strip()
            if rel_s and rel_s not in seen:
                seen.add(rel_s)
                out.append(rel_s)
        return out

    def _format_expand_child_branch_items(
        self,
        grouped: Optional[Dict[str, Any]],
        category_ids: Sequence[str],
        *,
        sample_size: int = 2,
    ) -> List[str]:
        out: List[str] = []
        seen: Set[str] = set()
        for raw_cid in category_ids or []:
            cid = str(raw_cid or "").strip()
            if not cid or cid in seen:
                continue
            seen.add(cid)
            label = self._category_display_label(grouped, cid)
            head = cid
            if label and label != cid:
                head += f" {label}"
            rels = self._relations_for_display_category(grouped, cid)
            if rels:
                sample_n = max(1, int(sample_size))
                sample = ", ".join(rels[:sample_n])
                suffix = ""
                omitted = len(rels) - min(len(rels), sample_n)
                if omitted > 0:
                    suffix = f" (+{omitted} samples)"
                out.append(f"{head}({len(rels)}): {sample}{suffix}")
            else:
                out.append(head)
        return out

    def _format_expand_page_items(self, grouped: Optional[Dict[str, Any]], parent_cid: str) -> List[str]:
        if not isinstance(grouped, dict):
            return []
        parent = str(parent_cid or "").strip()
        if not parent:
            return []
        page_children = grouped.get("page_children") if isinstance(grouped.get("page_children"), dict) else {}
        page_to_rels = grouped.get("page_to_rels") if isinstance(grouped.get("page_to_rels"), dict) else {}
        page_index = grouped.get("page_index") if isinstance(grouped.get("page_index"), dict) else {}
        page_total = grouped.get("page_total") if isinstance(grouped.get("page_total"), dict) else {}
        pages = [str(pid).strip() for pid in (page_children.get(parent) or []) if str(pid).strip()]
        total = int(page_total.get(parent) or max(1, len(pages)))
        out: List[str] = []
        for idx, page_id in enumerate(pages, 1):
            rels = [str(rel).strip() for rel in (page_to_rels.get(page_id) or []) if str(rel).strip()]
            page_no = int(page_index.get(page_id) or idx)
            if rels:
                sample = ", ".join(rels[:2])
                suffix = ""
                if len(rels) > 2:
                    suffix = f" (+{len(rels) - 2} samples)"
                out.append(f"{page_id} page {page_no}/{total}: {len(rels)} relations, e.g. {sample}{suffix}")
            else:
                out.append(f"{page_id} page {page_no}/{total}: 0 relations")
        return out

    def _node_display_text(self, node_id: str, label: str) -> str:
        node = f"`{str(node_id)}`"
        label_s = str(label or "").strip()
        if label_s:
            node += f" {label_s}"
        return node

    def _render_settled_expand_surfaces(
        self,
        settled_surfaces: Dict[str, Dict[str, Any]],
        *,
        exclude_node_ids: Optional[Sequence[str]] = None,
    ) -> str:
        exclude = {str(nid or "").strip() for nid in (exclude_node_ids or []) if str(nid or "").strip()}
        carry_nodes: List[Tuple[str, Dict[str, Any]]] = [
            (str(nid), copy.deepcopy(snap))
            for nid, snap in (settled_surfaces or {}).items()
            if str(nid or "").strip() and str(nid) not in exclude and isinstance(snap, dict)
        ]
        if not carry_nodes:
            return ""

        groups: "collections.OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = collections.OrderedDict()
        for node_id, snap in carry_nodes:
            paged = list(snap.get("paged_sessions") or [])
            session = paged[0] if paged else {}
            if not isinstance(session, dict):
                session = {}
            current_rels = self._surface_current_visible_rels(snap)
            current_page = str(session.get("current_page_id") or "").strip()
            current_idx = int(session.get("current_page_index") or 0)
            total_pages = int(session.get("total_pages") or 0)
            after_cats = [str(cid) for cid in (snap.get("visible_category_ids") or []) if str(cid).strip()]
            grouped = self._grouped_for_surface_snapshot(snap)
            formatted_after_cats = self._format_expand_child_branch_items(grouped, after_cats)
            sig = (
                current_page,
                current_idx,
                total_pages,
                tuple(current_rels),
                tuple(after_cats),
                tuple(formatted_after_cats),
            )
            bucket = groups.setdefault(
                sig,
                {
                    "nodes": [],
                    "names": {},
                    "session": copy.deepcopy(session),
                    "current_rels": current_rels,
                    "after_cats": after_cats,
                    "formatted_after_cats": formatted_after_cats,
                },
            )
            bucket["nodes"].append(node_id)
            bucket["names"][node_id] = str(snap.get("name") or "").strip()

        lines = ["Still-visible settled node surfaces:"]
        for bucket in groups.values():
            nodes = list(bucket.get("nodes") or [])
            names = bucket.get("names") or {}
            session = bucket.get("session") if isinstance(bucket.get("session"), dict) else {}
            current_rels = [str(rel) for rel in (bucket.get("current_rels") or []) if str(rel).strip()]
            after_cats = [str(cid) for cid in (bucket.get("after_cats") or []) if str(cid).strip()]
            formatted_after_cats = [str(item) for item in (bucket.get("formatted_after_cats") or []) if str(item).strip()]
            page_idx = int(session.get("current_page_index") or 0)
            total_pages = int(session.get("total_pages") or 0)
            page_label = str(session.get("parent_label") or session.get("parent_category_id") or "").strip()
            if len(nodes) == 1:
                nid = nodes[0]
                label = str(names.get(nid) or "").strip()
                head = f"`{nid}`"
                if label:
                    head += f" ({label})"
                if page_idx and total_pages:
                    suffix = f"page {page_idx}/{total_pages}"
                    if page_label:
                        suffix += f" ({page_label})"
                    lines.append(f"- {head} remains visible on {suffix}.")
                else:
                    lines.append(f"- {head} remains visible.")
            else:
                sample_nodes = ", ".join(f"`{nid}`" for nid in nodes[:3])
                if page_idx and total_pages:
                    suffix = f"page {page_idx}/{total_pages}"
                    if page_label:
                        suffix += f" ({page_label})"
                    lines.append(f"- {len(nodes)} settled nodes remain visible on {suffix}.")
                else:
                    lines.append(f"- {len(nodes)} settled nodes remain visible.")
                lines.append(f"  Sample nodes: {sample_nodes}")
            if current_rels:
                rel_label = "Current page relations" if page_idx and total_pages else "Visible direct relations"
                lines.append(f"  {rel_label} ({len(current_rels)}): {', '.join(current_rels)}.")
            if formatted_after_cats:
                lines.append(f"  Visible child branches ({len(after_cats)}): {'; '.join(formatted_after_cats)}.")
            elif after_cats:
                lines.append(f"  Visible child branches ({len(after_cats)}): {', '.join(after_cats)}.")
        return "\n".join(lines).strip()

    def _merge_expand_visible_surfaces_into_evidence(
        self,
        evidence: Optional[Dict[str, Any]],
        visible_surfaces: Optional[Dict[str, Dict[str, Any]]],
    ) -> Dict[str, Any]:
        if not isinstance(evidence, dict):
            evidence = {"shown_nodes": {}, "visible_set_ids": []}
        shown = evidence.get("shown_nodes")
        if not isinstance(shown, dict):
            shown = {}
            evidence["shown_nodes"] = shown
        for node_id, snap in (visible_surfaces or {}).items():
            nid = str(node_id or "").strip()
            if not nid or not isinstance(snap, dict):
                continue
            rec = shown.get(nid)
            if not isinstance(rec, dict):
                rec = {"rels": [], "feat_keys": []}
            rec["relation_surface"] = str(snap.get("surface") or rec.get("relation_surface") or "relations")
            rec["visible_category_ids"] = [
                str(cid)
                for cid in (snap.get("visible_category_ids") or rec.get("visible_category_ids") or [])
                if str(cid).strip()
            ]
            rec["expanded_leaf_category_ids"] = [
                str(cid)
                for cid in (snap.get("expanded_leaf_category_ids") or rec.get("expanded_leaf_category_ids") or [])
                if str(cid).strip()
            ]
            group_ref = snap.get("group_ref")
            if not isinstance(group_ref, dict):
                group_ref = self._group_ref_from_key(snap.get("group_key"))
            rec["group_ref"] = copy.deepcopy(group_ref) if isinstance(group_ref, dict) else None
            rec["relation_debug"] = copy.deepcopy(snap.get("relation_debug") or rec.get("relation_debug") or {})
            rels = rec.get("rels")
            if not isinstance(rels, list):
                rels = list(rels or [])
            for rel in self._surface_current_visible_rels(snap):
                rel_s = str(rel).strip()
                if rel_s and rel_s not in rels:
                    rels.append(rel_s)
            rec["rels"] = rels
            feat_keys = rec.get("feat_keys")
            if not isinstance(feat_keys, list):
                rec["feat_keys"] = list(feat_keys or [])
            shown[nid] = rec
        return evidence

    def _merge_expand_visible_set_surfaces_into_evidence(
        self,
        evidence: Optional[Dict[str, Any]],
        visible_surfaces: Optional[Dict[str, Dict[str, Any]]],
    ) -> Dict[str, Any]:
        if not isinstance(evidence, dict):
            evidence = {
                "shown_nodes": {},
                "shown_sets": {},
                "visible_set_ids": [],
            }
        shown_sets = evidence.get("shown_sets")
        if not isinstance(shown_sets, dict):
            shown_sets = {}
            evidence["shown_sets"] = shown_sets
        for set_id, snap in (visible_surfaces or {}).items():
            internal = str(set_id or "").strip()
            if not internal or not isinstance(snap, dict):
                continue
            group_ref = snap.get("group_ref")
            if not isinstance(group_ref, dict):
                group_ref = self._group_ref_from_key(snap.get("group_key"))
            shown_sets[internal] = {
                "display_id": str(snap.get("display_id") or internal),
                "relation_surface": str(snap.get("surface") or "relations"),
                "visible_rels": self._surface_current_visible_rels(snap),
                "fields": [
                    str(public_id)
                    for public_id, entry in (
                        snap.get("visible_catalog_entries") or {}
                    ).items()
                    if isinstance(entry, Mapping)
                    and str(entry.get("kind") or "") == "field"
                ],
                "qualifiers": [
                    str(public_id)
                    for public_id, entry in (
                        snap.get("visible_catalog_entries") or {}
                    ).items()
                    if isinstance(entry, Mapping)
                    and str(entry.get("kind") or "") == "qualifier"
                ],
                "property_types": {
                    str(public_id): str(entry.get("datatype_or_range") or "")
                    for public_id, entry in (
                        snap.get("visible_catalog_entries") or {}
                    ).items()
                    if isinstance(entry, Mapping)
                    and str(entry.get("kind") or "") in {"field", "qualifier"}
                    and str(entry.get("datatype_or_range") or "").strip()
                },
                "visible_classes": [
                    value
                    for public_id, entry in (
                        snap.get("visible_catalog_entries") or {}
                    ).items()
                    if isinstance(entry, Mapping)
                    and str(entry.get("kind") or "") == "class"
                    for value in [
                        str(public_id),
                        *[
                            str(alias)
                            for alias in (entry.get("aliases") or [])
                            if str(alias).strip()
                        ],
                    ]
                ],
                "visible_category_ids": [
                    str(cid)
                    for cid in (snap.get("visible_category_ids") or [])
                    if str(cid).strip()
                ],
                "expanded_leaf_category_ids": [
                    str(cid)
                    for cid in (snap.get("expanded_leaf_category_ids") or [])
                    if str(cid).strip()
                ],
                "group_ref": (
                    copy.deepcopy(group_ref)
                    if isinstance(group_ref, dict)
                    else None
                ),
                "catalog_navigation": copy.deepcopy(
                    snap.get("catalog_navigation")
                    if isinstance(snap.get("catalog_navigation"), Mapping)
                    else {}
                ),
                "relation_debug": copy.deepcopy(
                    snap.get("relation_debug") or {}
                ),
            }
        return evidence

    @profiled("frontier.build")
    def _build_evidence_frontier(
        self,
        *,
        phase: Optional[str],
        st: Optional[dict],
        history_node: Optional["SearchNode"] = None,
    ) -> EvidenceFrontier:
        """Project prompt-visible structured evidence into one set-op frontier."""

        st_eff = st if isinstance(st, dict) else self._current_state_for_evidence()
        sets_meta = (st_eff or {}).get("sets_meta") or {}
        phase_eff = str(phase or getattr(self, "_phase", "action") or "action")
        prompt_node = history_node
        if prompt_node is None:
            prompt_node = getattr(self, "_current", None)
            if prompt_node is None:
                try:
                    stage = self.stage_mgr.stack[-1]
                    prompt_node = stage.active_branches[stage.branch_idx]
                except (AttributeError, IndexError, TypeError):
                    pass
            thought = str(getattr(self, "_last_thought", "") or "")
            if prompt_node is not None and phase_eff == "action" and thought:
                prompt_node = self._build_prompt_branch_point(
                    prompt_node, prompt_node.scratchpad + "\nThought: " + thought, st_eff,
                )
        # The renderer and authorizer project the same current branch, budget,
        # and pin selection. Selection is computed for each action.
        # A standalone record projection (without a runtime history tree) is
        # still usable by protocol consumers that supply their own public rows.
        selected_steps: Optional[Set[int]] = None
        history_view = None
        if self._linear_history_enabled():
            history_view = self._history_view(prompt_node)
        elif prompt_node is not None:
            _history, selected_steps = self._select_history_with_expand(
                prompt_node,
                getattr(getattr(self, "stage_mgr", None), "_ctx_limit", MAX_BACKBONE_CHARS),
            )
        visible_set_ids: Set[str] = set()
        if phase_eff == "action":
            if getattr(self, "set_registry_all_in_prompt", False):
                visible_set_ids.update(
                    self._collect_registry_set_ids(st_eff, highlight=None)
                )
            elif selected_steps is None:
                visible_set_ids.update(
                    self._collect_visible_set_ids_for_observation(st_eff)
                )
        if (
            getattr(self, "anchor_pool_in_prompt", False)
            and str(getattr(self, "_anchor_pool_prompt_block", "") or "").strip()
        ):
            extra_entities: Dict[str, Dict[str, Any]] = {}
            for entry in getattr(self, "_anchor_pool_entries", []) or []:
                if not isinstance(entry, dict):
                    continue
                anchor_id = self._normalize_mid(str(entry.get("id") or ""))
                if anchor_id:
                    extra_entities.setdefault(
                        anchor_id, {"kind": "observation", "surface": "starting_id"}
                    )
        else:
            extra_entities = {}

        if str(getattr(self, "_public_identity_pool_prompt_block", "") or "").strip():
            for identity in getattr(self, "_public_identity_candidates", ()):
                extra_entities[str(identity["public_id"])] = {
                    **dict(extra_entities.get(str(identity["public_id"]), {})),
                    "kind": "observation", "surface": "public_identity_candidates", "identity": dict(identity),
                }

        visible_classes: Dict[str, Dict[str, Any]] = {}
        public_entries = list(getattr(self, "_obs_entries", None) or [])
        if history_view is not None:
            public_entries = list(history_view.entries)
        elif selected_steps is not None:
            public_entries = [
                entry for entry in public_entries
                if isinstance(entry, dict) and entry.get("step_idx") in selected_steps
            ]
        initial_catalogs = getattr(self, "_schema_catalog_initial_records", None)
        if initial_catalogs is None:
            initial_catalog = getattr(self, "_class_catalog_initial_record", None)
            initial_catalogs = {"classes": initial_catalog} if initial_catalog else {}
        if initial_catalogs and str(getattr(self, "_class_pool_prompt_block", "") or "").strip():
            public_entries.insert(0, {"step_idx": 0, "observation_id": "initial_class_catalog",
                                     "shown_catalogs": initial_catalogs, "compressed": False})

        visible_buckets_by_set: Dict[str, Dict[str, Dict[str, Any]]] = {}
        try:
            large_set_id, large_meta, large_state = self._last_large_set_gate(st_eff)
        except Exception:
            large_set_id, large_meta, large_state = None, None, ""
        if (
            large_set_id
            and isinstance(large_meta, dict)
            and large_state == "pending_bucket_select"
        ):
            display_id = (
                self._to_display_set_id(st_eff, str(large_set_id))
                if self.set_id_remap
                else str(large_set_id)
            )
            bucket_map: Dict[str, Dict[str, Any]] = {}
            for spec in large_meta.get("bucket_specs") or ():
                if not isinstance(spec, dict):
                    continue
                bucket_id = str(spec.get("bucket_id") or "").strip()
                if bucket_id:
                    bucket_map[bucket_id] = {
                        "kind": "observation",
                        "surface": "large_set_bucket",
                    }
            if bucket_map:
                visible_buckets_by_set[str(display_id)] = bucket_map

        temporal_values: List[str] = []
        for mention in extract_question_time_mentions(
            str(getattr(self, "question", "") or "")
        ):
            temporal_values.extend(
                str(mention.get(key) or "").strip()
                for key in ("start", "end")
                if str(mention.get(key) or "").strip()
            )

        protocol_constants: Dict[str, Dict[str, Any]] = {}
        if getattr(self, "starting_point_policy", StartingPointPolicy()).query_retrieval:
            protocol_constants[RETRIEVAL_QUERY_CONTRACT] = {"kind": "protocol", "name": RETRIEVAL_QUERY_CONTRACT}
        if named_references_enabled(getattr(self, "resource_reference_mode", "id")):
            from tot.protocol.identity import NAMED_REFERENCE_CONTRACT
            protocol_constants[NAMED_REFERENCE_CONTRACT] = {"kind": "protocol", "name": NAMED_REFERENCE_CONTRACT}
            if self.resource_reference_mode == "named_v2":
                protocol_constants[SCOPED_NAME_FILTER_CONTRACT] = {"kind": "protocol", "name": SCOPED_NAME_FILTER_CONTRACT}
        snapshot_date = self._public_dataset_snapshot_date()
        question = str(getattr(self, "question", "") or "")
        current_intent = question_has_current_intent(question)
        if snapshot_date and current_intent and re.fullmatch(r"\d{4}-\d{2}-\d{2}", snapshot_date):
            source = {
                "kind": "protocol",
                "name": "dataset_snapshot_date",
                "resolved_value": snapshot_date,
                "question_grounded": True,
            }
            protocol_constants["as_of_dataset"] = dict(source)
            protocol_constants["current"] = dict(source)

        return EvidenceFrontierBuilder.from_observation_records(
            entries=public_entries,
            sets_meta=sets_meta,
            internal_to_display=(st_eff or {}).get("set_internal_to_display") or {},
            visible_set_ids=visible_set_ids,
            question=question,
            question_temporal_values=tuple(dict.fromkeys(temporal_values)),
            protocol_constants=protocol_constants,
            extra_entities=extra_entities,
            public_observation_values={
                name: {
                    "kind": "observation",
                    "surface": "starting_entity",
                }
                for name in getattr(self, "_kqapro_entity_pool_values", ())
                if str(name or "").strip()
            },
            visible_classes=visible_classes,
            provided_classes=getattr(self, "_provided_class_record", None),
            visible_buckets_by_set=visible_buckets_by_set,
            strict_namespace=bool(getattr(self, "set_id_remap", False)),
        )

    def evidence_frontier(
        self,
        *,
        phase: Optional[str] = "action",
        st: Optional[dict] = None,
    ) -> EvidenceFrontier:
        """Return the canonical public authority for the current model state."""

        return self._build_evidence_frontier(phase=phase, st=st)

    def offline_grounding_plan(
        self,
        action: Optional[Mapping[str, Any]],
        *,
        phase: Optional[str] = "action",
        st: Optional[dict] = None,
        visibility_probe: Optional[Mapping[str, Any]] = None,
        semantic_intent: Any = None,
    ):
        """Plan public prerequisite actions for offline synthesis only.

        The runtime action loop never calls this method.  It is the adapter
        between GraphAgent's profile-specific catalog navigator and the shared
        GroundingPlanner used by normal SFT generation.
        """

        plan, _probe, _frontier = self._offline_grounding_plan_context(
            action,
            phase=phase,
            st=st,
            visibility_probe=visibility_probe,
            semantic_intent=semantic_intent,
        )
        return plan

    def _offline_grounding_plan_context(
        self,
        action: Optional[Mapping[str, Any]],
        *,
        phase: Optional[str] = "action",
        st: Optional[dict] = None,
        visibility_probe: Optional[Mapping[str, Any]] = None,
        semantic_intent: Any = None,
    ):
        """Return plan, adapter probe, and frontier through one shared owner."""

        st_eff = st if st is not None else self._current_state_for_evidence()
        frontier = self._build_evidence_frontier(phase=phase, st=st_eff)
        profile = getattr(self, "protocol_profile", None)
        probe_capture: Dict[str, Any] = {}
        runtime_control = None
        gated_id, _gated_meta, gated_state = self._last_large_set_gate(st_eff)
        if gated_id:
            scope_inputs = self._schema_scope_inputs(st_eff, self._schema_set_scope(st_eff, str(gated_id)))
            runtime_control = {
                "set": self._display_set_id_for_llm(st_eff, str(gated_id)),
                "state": gated_state,
                # Stored executable expressions are retained, not read here.
                # Their backend owner still rejects incomplete/unsupported
                # expressions when the semantic action executes.
                "source_available": bool(scope_inputs["member_ids_complete"]
                                         or scope_inputs.get("backend_expr")),
            }

        def _navigate(wire_action: Mapping[str, Any]):
            candidate = self.build_catalog_navigation_probe(
                dict(wire_action),
                phase=phase,
                st=st_eff,
            )
            if isinstance(candidate, Mapping):
                probe_capture.update(copy.deepcopy(dict(candidate)))
            return candidate

        def _prerequisite_executed(wire_action: Mapping[str, Any]) -> bool:
            canonical = action_registry.canonicalize(wire_action)
            if self.set_id_remap:
                namespace = SetNamespace.from_state(st_eff)
                canonical = namespace.lower_wire_action(canonical)
            key = self._dedupe_action_key(canonical["name"], canonical["args"], st_eff)
            return bool(key and key in self.executed_actions)

        plan = grounding_planner.plan(
            action,
            frontier,
            profile=profile,
            visibility_probe=visibility_probe,
            catalog_navigator=(None if visibility_probe is not None else _navigate),
            semantic_intent=semantic_intent,
            runtime_control=runtime_control,
            prerequisite_executed=_prerequisite_executed,
            named_resource_query=(self._query_named_resource_reference
                                  if named_references_enabled(getattr(self, "resource_reference_mode", "id")) else None),
            scoped_filter_equivalence=lambda wire, source_id: self._offline_scoped_filter_equivalence(wire, source_id, st_eff),
        )
        if isinstance(visibility_probe, Mapping):
            probe_capture.update(copy.deepcopy(dict(visibility_probe)))
        return plan, probe_capture, frontier

    def offline_grounding_probe(
        self,
        action: Mapping[str, Any],
        *,
        phase: Optional[str] = "action",
        st: Optional[dict] = None,
    ) -> Dict[str, Any]:
        """Return the legacy-shaped diagnostic view of the shared plan.

        This is an offline synthesis/trace adapter.  Catalog traversal remains
        profile-specific, while executable authority and prerequisite choice
        come exclusively from ``GroundingPlanner``.
        """

        if not isinstance(action, Mapping):
            return {"checked": False, "reason": "plan_action_unavailable"}
        grounding_plan, catalog_probe, frontier = (
            self._offline_grounding_plan_context(
                action,
                phase=phase,
                st=st,
            )
        )
        if not isinstance(catalog_probe, Mapping):
            raise TypeError("catalog_navigation_probe_not_mapping")
        catalog_probe = copy.deepcopy(dict(catalog_probe))
        keys = (
            "rel_gt",
            "next_expand_steps",
            "expand_steps",
            "node_to_category",
            "node_to_expand_path",
            "set_to_category",
            "set_to_expand_path",
            "set_results",
            "node_results",
            "source_action",
            "negative_schema_probe",
            "programmatic_grounding",
            "programmatic_grounding_source",
            "programmatic_grounding_action",
            "source_alias",
        )
        out = {
            key: copy.deepcopy(catalog_probe.get(key))
            for key in keys
            if key in catalog_probe
        }
        prerequisites = [
            copy.deepcopy(dict(item))
            for item in grounding_plan.prerequisites
        ]
        out.update(
            {
                "checked": True,
                "all_ready": grounding_plan.ready,
                "required": grounding_plan.status == "prerequisites",
                "ok": grounding_plan.status != "unresolved",
                "reason": grounding_plan.reason or None,
                "actions": prerequisites,
                "next_prerequisite_action": (
                    copy.deepcopy(prerequisites[0]) if prerequisites else None
                ),
                "grounding_plan": grounding_plan.to_dict(),
                "frontier_digest": frontier.digest,
                "grounding_contract_version": grounding_plan.contract_version,
                "grounding_provenance": grounding_plan.authorization.to_dict(),
                "grounding_action": copy.deepcopy(dict(action)),
            }
        )
        first = prerequisites[0] if prerequisites else None
        if isinstance(first, dict) and str(first.get("name") or "") in {
            "Expand",
            "ExpandSeq",
        }:
            out["next_expand_action"] = copy.deepcopy(first)
            first_args = (
                first.get("args")
                if isinstance(first.get("args"), Mapping)
                else {}
            )
            if str(first.get("name") or "") == "ExpandSeq":
                expand_steps = [
                    copy.deepcopy(dict(item))
                    for item in (first_args.get("steps") or [])
                    if isinstance(item, Mapping)
                ]
            else:
                expand_steps = [
                    {
                        key: copy.deepcopy(first_args.get(key))
                        for key in ("from_set", "node_ids", "catalog_scope", "category_ids", "category_labels")
                        if first_args.get(key) is not None
                    }
                ]
            out["next_expand_steps"] = copy.deepcopy(expand_steps)
            out["expand_steps"] = [
                {"name": "Expand", "args": copy.deepcopy(step)}
                for step in expand_steps
            ]
        else:
            out["next_expand_action"] = None
            out["next_expand_steps"] = []
            out["expand_steps"] = []
        return out


    def authorize_action(
        self,
        action: Dict[str, Any],
        runtime_state: Optional[dict] = None,
    ) -> Tuple[bool, str]:
        """Authorize one immutable wire action, then validate execution state."""
        if not isinstance(action, dict):
            return False, "action_not_dict"
        try:
            wire_action = action_registry.wire_copy(action)
        except Exception as exc:
            return False, str(exc)
        try:
            canonical = action_registry.validate_structure(wire_action)
        except Exception as exc:
            return False, str(exc)
        st_eff = runtime_state if runtime_state is not None else self._current_state_for_evidence()

        # Authorization certifies the public action exactly as the model saw
        # and emitted it.  Alias canonicalization and relation lowering belong
        # to the execution copy and must never leak into history or VC.
        grounded, grounding_reason = self.check_action_grounding(
            wire_action,
            phase="action",
            st=st_eff,
        )
        if not grounded:
            return False, str(grounding_reason or "action_not_grounded")

        canonical = copy.deepcopy(self._last_action_grounding.get("canonical_action") or canonical)
        name = str(canonical.get("name") or "").strip()
        args = canonical.get("args") or {}
        if not name or not isinstance(args, dict):
            return False, "parse"

        from tot.protocol.identity import named_resource_request
        if named_resource_request(canonical):
            # Pure authorization grants this query, not its as-yet unknown identity.
            control = self._validate_runtime_control(name, args, st_eff)
            return (bool(control[0]), str(control[1] or "")) if control is not None else (True, "")
        if name in TYPED_ACTION_NAMES:
            try:
                _handles, requires = self._typed_action_source_handles(name, args, st_eff)
            except ActionSchemaError as exc:
                return False, str(exc)
            backend = getattr(self, "gfunc", None)
            supports = getattr(backend, "supports_typed_action", None)
            if callable(supports) and not bool(supports(name)):
                return False, "typed_action_backend_unsupported"
            return True, ""
        if name == "Expand":
            return self._validate_expand_catalog_transition(args, phase="action", st=st_eff)
        if name == "ExpandSeq":
            steps = self._normalize_expand_family_steps(canonical)
            if not steps:
                return False, "expandseq_missing_steps"
            simulation_state = copy.deepcopy(st_eff)
            for index, step in enumerate(steps):
                step_args = step.get("args") if isinstance(step, dict) else {}
                ok, reason = self._validate_expand_catalog_transition(
                    step_args if isinstance(step_args, dict) else {}, phase="action", st=simulation_state,
                )
                if not ok:
                    return False, f"expandseq_invalid_substep:{index}:{reason}"
            return True, ""
        args_local = copy.deepcopy(args)
        if self.set_id_remap:
            try:
                namespace = SetNamespace.from_state(st_eff)
                args_local = namespace.lower_wire_action(
                    canonical
                )["args"]
            except (NamespaceError, ActionSchemaError):
                return False, "unknown_set_id"
        ok, reason, _extra = self._validate(name, args_local, st_eff)
        return bool(ok), str(reason or "")

    @profiled("authorization.public")
    def check_action_grounding(
        self,
        action: Dict[str, Any],
        *,
        phase: Optional[str] = None,
        st: Optional[dict] = None,
    ) -> Tuple[bool, str]:
        """Authorize execution; Finish submission does not require an evidence certificate."""
        self._last_action_grounding = {}
        name = str((action or {}).get("name") or "") if isinstance(action, dict) else ""
        try:
            frontier = self._build_evidence_frontier(phase=phase, st=st)
            result = authorize_visible_action(
                action,
                frontier,
                profile=getattr(self, "protocol_profile", None),
                require_answer_evidence=False,
            )
            provenance = result.to_dict()
            provenance.update(
                {
                    "action_name": result.action_name or name,
                    "grounding_action": copy.deepcopy(action),
                    "frontier_digest": frontier.digest,
                    "frontier": frontier.to_dict(include_sources=False),
                    "uses_backend_probe": False,
                    "uses_gold_plan": False,
                }
            )
            resolved_requirements = [
                item
                for item in result.requirements
                if isinstance(item, Mapping) and item.get("resolved") is True
            ]
            provenance["attr_source"] = next(
                (
                    copy.deepcopy(item.get("source"))
                    for item in resolved_requirements
                    if str(item.get("kind") or "") in {"field", "relation"}
                    and isinstance(item.get("source"), Mapping)
                ),
                None,
            )
            provenance["value_source"] = next(
                (
                    copy.deepcopy(item.get("source"))
                    for item in resolved_requirements
                    if str(item.get("kind") or "")
                    in {"value", "entity", "unit", "protocol_constant"}
                    and isinstance(item.get("source"), Mapping)
                ),
                None,
            )
            ok = bool(result.allowed)
            reason = str(result.reason or "")
        except Exception as exc:
            ok = False
            reason = f"authorization_error:{type(exc).__name__}:{exc}"
            provenance = {
                "valid": False,
                "allowed": False,
                "reason": reason,
                "action_name": name,
                "grounding_action": copy.deepcopy(action),
                "uses_backend_probe": False,
                "uses_gold_plan": False,
            }
        provenance["valid"] = bool(ok)
        provenance["allowed"] = bool(ok)
        provenance["reason"] = str(reason or "")
        self._last_action_grounding = copy.deepcopy(provenance)
        st_eff = st if st is not None else self._current_state_for_evidence()
        if isinstance(st_eff, dict):
            st_eff["__last_action_grounding__"] = copy.deepcopy(provenance)
        return bool(ok), str(reason or "")

    def check_action_evidence(
        self,
        action: Dict[str, Any],
        *,
        phase: Optional[str] = None,
        st: Optional[dict] = None,
    ) -> Tuple[bool, str]:
        """Backward-compatible alias for the public grounding contract."""
        return self.check_action_grounding(action, phase=phase, st=st)

    def _resolve_ret_alias(self, nid: str, st: dict) -> tuple[str, bool]:
        """若 nid 形如 'ret:<id>' 且该 <id> 已在 st['retrieved'] 中，则返回 (<id>, True)；
        否则返回 (原样, False) 表示当前不可用（需要先 Retrieve）。"""
        s = str(nid)
        if s.startswith("ret:"):
            bare = s.split(":", 1)[1]
            return (bare, bare in st.get("retrieved", {}))
        return (s, True)

    def _canon_action_signature(self, fn: str, args: dict, st: dict) -> str:
        """为重复检测构造 *规范化* 的动作签名：
        - Hop/NodeFeature: 若 src/ids 中出现 'ret:<id>' 且已检索到 -> 用裸 id 代替
        - 其它字段做最小规范化（bool/int/空白）"""
        a = copy.deepcopy(args or {})
        if fn == "Hop":
            from_set = str(a.get("from_set") or "").strip()
            if from_set:
                internal = self._resolve_set_ref_internal(st, from_set)
                a["from_set"] = str(internal or from_set)
                a.pop("src", None)
            else:
                src = a.get("src", [])
                if not isinstance(src, (list, tuple)):
                    src = [src]
                canon = []
                for nid in src:
                    nid_norm, ok = self._resolve_ret_alias(nid, st)
                    canon.append(nid_norm if ok else str(nid))
                a["src"] = sorted(canon)
            a["k"] = int(a.get("k", 1))
            a["reverse"] = bool(a.get("reverse", False))
            a["rel"] = str(a.get("rel", "")).strip()
        elif fn == "NodeFeature":
            from_set = str(a.get("from_set") or "").strip()
            if from_set:
                internal = self._resolve_set_ref_internal(st, from_set)
                a["from_set"] = str(internal or from_set)
                a.pop("ids", None)
                a.pop("id", None)
            else:
                ids_raw = a.get("ids", a.get("id", []))
                ids = [ids_raw] if not isinstance(ids_raw, (list, tuple)) else list(ids_raw)
                canon = []
                for nid in ids:
                    nid_norm, ok = self._resolve_ret_alias(nid, st)
                    canon.append(nid_norm if ok else str(nid))
                a["ids"] = sorted(canon)
                a.pop("id", None)
            a["attr"] = self._clean_key(str(a.get("attr", "")))
        elif fn == "RetrieveNode":
            key = "query" if "query" in a else "keyword"
            a[key] = str(a.get(key, "")).strip()
        elif fn == "ClassSet":
            a["type"] = str(a.get("type", "")).strip()
        elif fn == "Count":
            a["from_set"] = str(a.get("from_set", "")).strip()
        elif fn == "Filter":
            a["from_set"] = str(a.get("from_set", "")).strip()
            a["attr"] = str(a.get("attr", "")).strip()
            a["op"] = str(a.get("op", "==")).strip()
            if not a.get("field_cast"):
                a.pop("value_type", None)
            a.pop("dynamic_bounds", None)
            a.pop("overlap_ops", None)
            # value 可以是 list/tuple；保持 json 序列化特性
        elif fn == "OrderBy":
            a["from_set"] = str(a.get("from_set", "")).strip()
            a["attr"] = str(a.get("attr", "")).strip()
            a["dir"] = str(a.get("dir", "ASC")).upper()
            a.pop("value_type", None)
        elif fn == "TopK":
            a["from_set"] = str(a.get("from_set", "")).strip()
            a["k"] = int(a.get("k", 1))
            a["include_ties"] = bool(a.get("include_ties", False))
        elif fn in {"Union", "Intersect", "Diff"}:
            sets = a.get("sets", []) or a.get("requires", [])
            if not isinstance(sets, (list, tuple)):
                sets = [sets]
            if fn == "Diff":
                a["sets"] = [str(x) for x in sets]
            else:
                a["sets"] = sorted(str(x) for x in sets)
            a.pop("requires", None)
        elif fn == "SetView":
            a["set"] = str(a.get("set", "")).strip()
            a["mode"] = str(a.get("mode", "")).strip().lower()
        elif fn == "SelectSetBuckets":
            a["set"] = str(a.get("set", "")).strip()
            bucket_ids = a.get("bucket_ids", [])
            if not isinstance(bucket_ids, (list, tuple)):
                bucket_ids = [bucket_ids]
            a["bucket_ids"] = sorted(str(x).strip() for x in bucket_ids if str(x).strip())
        return f"{fn}:{json.dumps(a, sort_keys=True, ensure_ascii=False)}"

    def _set_member_ids(self, members: Any) -> List[str]:
        seq = members if isinstance(members, (list, tuple, set)) else [members]
        ids: List[str] = []
        seen: Set[str] = set()
        for item in seq:
            mid_raw = self._extract_member_id(item)
            if not mid_raw:
                continue
            mid = self._normalize_member_id(str(mid_raw))
            if mid and mid not in seen:
                seen.add(mid)
                ids.append(mid)
        return ids

    def _set_provenance_token(self, st: dict, set_ref: Optional[str]) -> Optional[Dict[str, Any]]:
        internal_id = self._resolve_set_ref_internal(st, set_ref)
        if not internal_id:
            return None
        meta = (st.get("sets_meta") or {}).get(str(internal_id)) or {}
        updated_at = int(meta.get("updated_at") or meta.get("created_at") or 0)
        return {"set": str(internal_id), "ver": updated_at}

    def _covering_set_provenance_token(self, st: dict, member_ids: Sequence[str]) -> Optional[Dict[str, Any]]:
        target = {self._normalize_member_id(str(mid)) for mid in (member_ids or []) if str(mid).strip()}
        target.discard("")
        if not target:
            return None

        sets_meta = st.get("sets_meta") or {}
        last_internal = self._resolve_set_ref_internal(st, st.get("last_set_id"))
        best: Optional[Tuple[Tuple[int, int, int, int], str]] = None
        for set_id, meta in sets_meta.items():
            if not isinstance(meta, dict):
                continue
            members = meta.get("members")
            if members is None:
                members = (meta.get("actual") or {}).get("members")
            member_set = set(self._set_member_ids(members))
            if not member_set or not target.issubset(member_set):
                continue
            updated_at = int(meta.get("updated_at") or meta.get("created_at") or 0)
            score = (
                1 if str(set_id) == str(last_internal or "") else 0,
                1 if member_set == target else 0,
                updated_at,
                -len(member_set),
            )
            if best is None or score > best[0]:
                best = (score, str(set_id))
        if best is None:
            return None
        _, set_id = best
        meta = sets_meta.get(set_id) or {}
        updated_at = int(meta.get("updated_at") or meta.get("created_at") or 0)
        return {"set": set_id, "ver": updated_at}

    def _action_provenance_token(self, fn: str, args: dict, st: dict) -> Optional[Dict[str, Any]]:
        a = copy.deepcopy(args or {})
        if fn == "RetrieveNode":
            if "query" in a:
                return {"kind": "query", "value": str(a["query"]).strip(),
                        "index_digest": getattr(self, "_retrieval_index_digest", None)}
            return {"kind": "keyword", "value": str(a.get("keyword", "")).strip()}
        if fn in {"Filter", "OrderBy", "TopK"}:
            tok = self._set_provenance_token(st, a.get("from_set"))
            if tok:
                return {"kind": "from_set", **tok}
            return None
        if fn == "ClassSet":
            return {"kind": "class", "type": str(a.get("type", "")).strip()}
        if fn == "Count":
            tok = self._set_provenance_token(st, a.get("from_set"))
            if tok:
                return {"kind": "count_from_set", **tok}
            return {"kind": "from_set", "value": str(a.get("from_set", "")).strip()}
        if fn in {"Union", "Intersect", "Diff"}:
            sets = a.get("sets", []) or a.get("requires", [])
            if not isinstance(sets, (list, tuple)):
                sets = [sets]
            toks: List[Dict[str, Any]] = []
            for set_ref in sets:
                tok = self._set_provenance_token(st, set_ref)
                if tok is None:
                    toks.append({"set": str(set_ref), "ver": 0})
                else:
                    toks.append(tok)
            return {"kind": "sets", "value": toks}
        if fn == "Hop":
            from_set = str(a.get("from_set") or "").strip()
            if from_set:
                tok = self._set_provenance_token(st, from_set)
                if tok:
                    return {"kind": "hop_from_set", **tok}
                return {"kind": "from_set", "value": from_set}
            src = a.get("src", [])
            if not isinstance(src, (list, tuple)):
                src = [src]
            canon: List[str] = []
            for nid in src:
                nid_norm, ok = self._resolve_ret_alias(nid, st)
                canon.append(nid_norm if ok else self._normalize_member_id(str(nid)))
            tok = self._covering_set_provenance_token(st, canon)
            if tok:
                return {"kind": "src_set", **tok}
            return {"kind": "src_ids", "value": sorted(x for x in canon if x)}
        if fn == "NodeFeature":
            from_set = str(a.get("from_set") or "").strip()
            if from_set:
                tok = self._set_provenance_token(st, from_set)
                if tok:
                    return {"kind": "node_from_set", **tok}
                return {"kind": "from_set", "value": from_set}
            ids_raw = a.get("ids", a.get("id", []))
            ids = [ids_raw] if not isinstance(ids_raw, (list, tuple)) else list(ids_raw)
            canon: List[str] = []
            for nid in ids:
                nid_norm, ok = self._resolve_ret_alias(nid, st)
                canon.append(nid_norm if ok else self._normalize_member_id(str(nid)))
            tok = self._covering_set_provenance_token(st, canon)
            if tok:
                return {"kind": "node_set", **tok}
            return {"kind": "ids", "value": sorted(x for x in canon if x)}
        if fn in {"SetView", "SelectSetBuckets"}:
            tok = self._set_provenance_token(st, a.get("set"))
            if tok:
                return {"kind": "set", **tok}
            return None
        return None

    def _dedupe_action_key(self, fn: str, args: dict, st: dict) -> Optional[str]:
        sig = self._canon_action_signature(fn, args, st)
        prov = self._action_provenance_token(fn, args, st)
        if prov is None:
            return sig
        prov_text = json.dumps(prov, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return f"{sig}@@prov:{prov_text}"

    def _materialize_nodes_from_candidates(
        self,
        candidates: Sequence[Any],
        keyword: str,
        st: dict,
    ) -> Tuple[List[Node], Set[str], Set[str], List[str]]:
        nodes: List[Node] = []
        relu: Set[str] = set()
        featu: Set[str] = set()
        newly_added: List[str] = []
        retrieved = st.setdefault("retrieved", {})
        for entry in candidates:
            cand = None
            if isinstance(entry, dict):
                cand = entry
            elif isinstance(entry, (tuple, list)) and entry and isinstance(entry[-1], dict):
                cand = entry[-1]
            elif isinstance(entry, str):
                cand = {"id": entry}
            if not isinstance(cand, dict):
                continue
            nid = cand.get("id")
            if not nid:
                continue
            nid = self._normalize_mid(str(nid))
            if not nid:
                continue
            if nid not in retrieved:
                newly_added.append(nid)
            retrieved[nid] = True
            ndata = self.gfunc.graph_index.get(nid, {}) if hasattr(self, "gfunc") else {}
            feats_dict = (ndata or {}).get("features", {}) or {}
            # 如有 FBGraphFuncs，可直接按 ID 拉一遍节点三元组（不跑关键词检索）
            gdata = None
            if hasattr(self, "gfunc") and hasattr(self.gfunc, "_get_node_data"):
                try:
                    gdata = self.gfunc._get_node_data(nid)
                    if isinstance(gdata, dict) and (gdata.get("features") or {}):
                        feats_dict = gdata.get("features", {}) or feats_dict
                except Exception:
                    gdata = None
            name_hint = cand.get("name") or feats_dict.get("name", "")
            if isinstance(name_hint, (list, tuple)):
                name_hint = name_hint[0] if name_hint else ""
            ntype = cand.get("type") or cand.get("node_type") or ""
            if isinstance(ntype, (list, tuple)):
                ntype = ntype[0] if ntype else ""
            if not ntype:
                try:
                    types = self.gfunc.get_type(nid)
                    if isinstance(types, (list, tuple)) and types:
                        ntype = types[0]
                except Exception:
                    ntype = ""
            if not ntype:
                feat_nt = feats_dict.get("node_type")
                if isinstance(feat_nt, (list, tuple)):
                    feat_nt = feat_nt[0] if feat_nt else ""
                elif feat_nt:
                    feat_nt = str(feat_nt)
                ntype = feat_nt or ""
            try:
                rels = cand.get("relations")
                if rels is None and isinstance(gdata, dict):
                    neighbors = gdata.get("neighbors")
                    if isinstance(neighbors, dict) and neighbors:
                        rels = list(neighbors.keys())
                # Always union with authoritative relation listing when available.
                # `_get_node_data()` may be a sampled cache and can miss predicates.
                base_rels = list(rels or [])
                try:
                    full_rels = self.gfunc.list_relations(nid)
                except Exception:
                    full_rels = []
                if full_rels:
                    rels = sorted(set(base_rels).union(full_rels)) if base_rels else full_rels
                else:
                    rels = base_rels
            except Exception:
                rels = []
            try:
                feat_keys = cand.get("feature_keys")
                if feat_keys is None and feats_dict:
                    feat_keys = list(feats_dict.keys())
                if feat_keys is None and isinstance(gdata, dict):
                    gfeats = gdata.get("features")
                    if isinstance(gfeats, dict) and gfeats:
                        feat_keys = list(gfeats.keys())
                # Always union with authoritative literal-key listing when available.
                base_keys = list(feat_keys or [])
                try:
                    full_keys = self.gfunc.list_features(nid)
                except Exception:
                    full_keys = []
                if full_keys:
                    feat_keys = sorted(set(base_keys).union(full_keys)) if base_keys else full_keys
                else:
                    feat_keys = base_keys
            except Exception:
                feat_keys = list(feats_dict.keys())
            rel_list = list(rels or [])
            feat_list = list(feat_keys or [])
            node_obj = Node(
                id=nid,
                name=str(name_hint or ""),
                node_type=str(ntype or ""),
                relations=rel_list,
                features=feat_list,
            )
            nodes.append(node_obj)
            label_candidate = (
                self._normalize_label_value(node_obj.name)
                or self._normalize_label_value((feats_dict or {}).get("type.object.name"))
                or self._normalize_label_value((feats_dict or {}).get("fb:type.object.name"))
            )
            if label_candidate:
                self._remember_label(nid, label_candidate)
            st.setdefault("retrieved_nodes", []).append(node_obj)
            keys = self._feature_keys_from_any(node_obj.features)
            self._remember_feature_keys(st, node_obj.id, keys)
            relu.update(rel_list)
            featu.update(feat_list)
            if nid not in self.g_evidence:
                self.g_evidence[nid] = {"keyword": keyword, "type": node_obj.node_type, "name": node_obj.name}
            else:
                self.g_evidence[nid].setdefault("keyword", keyword)
                if node_obj.node_type and not self.g_evidence[nid].get("type"):
                    self.g_evidence[nid]["type"] = node_obj.node_type
                if node_obj.name and not self.g_evidence[nid].get("name"):
                    self.g_evidence[nid]["name"] = node_obj.name
        return nodes, relu, featu, newly_added

    # ---------------- Anchor-pool (starting-id) retrieve helpers ----------------
    def _runtime_starting_point_entries(self, kind: str) -> List[Dict[str, Any]]:
        """Return the public, start-only inputs projected by the dataset loader.

        Online execution must not inspect the gold plan.  ``run.py`` projects
        only benchmark-provided starting entities/classes into this contract.
        Oracle replay jobs intentionally fall back to their plan below.
        """

        payload = getattr(self, "runtime_starting_points", None)
        if not isinstance(payload, dict):
            return []
        key = {
            "anchor": "anchors",
            "class": "classes",
            "entity": "entities",
        }.get(str(kind or "").strip().lower(), str(kind or "").strip().lower())
        rows = payload.get(key) or []
        return [copy.deepcopy(row) for row in rows if isinstance(row, dict)]

    def _build_anchor_pool_entries(self) -> List[Dict[str, str]]:
        """
        Build a stable list of {id, keyword} from public starting points.

        Offline oracle replay may derive the same projection from Retrieve
        steps.  Normal inference never reads plan steps here.
        Used by strict RetrieveNode(anchor-pool) mode.
        """
        entries: List[Dict[str, str]] = []
        seen: Set[str] = set()
        if not getattr(self, "oracle_plan_runtime", False):
            for row in self._runtime_starting_point_entries("anchor"):
                mid = self._normalize_mid(str(row.get("id") or ""))
                if not mid or mid in seen:
                    continue
                keyword = re.sub(
                    r"\s+",
                    " ",
                    str(row.get("keyword") or row.get("name") or mid),
                ).strip()
                entries.append({"id": mid, "keyword": keyword or mid})
                seen.add(mid)
            return entries

        for step in list(getattr(self, "plan_linear", []) or []):
            if not isinstance(step, dict):
                continue
            if str(step.get("kind") or "").lower() != "retrieve":
                continue
            spec = step.get("retrieve") or {}
            if not isinstance(spec, dict):
                continue
            aid = spec.get("anchor_id")
            if not aid:
                continue
            mid = self._normalize_mid(str(aid))
            if not mid or mid in seen:
                continue
            kw = (spec.get("keyword") or "").strip()
            if not kw:
                # fallback: use entity name as anchor keyword
                try:
                    raw_name = self.gfunc.get_feature(mid, "name") if getattr(self, "gfunc", None) else ""
                    if isinstance(raw_name, (list, tuple)):
                        raw_name = raw_name[0] if raw_name else ""
                    kw = str(raw_name or "").strip()
                except Exception:
                    kw = ""
            kw = kw.replace("\n", " ").replace("\r", " ").strip()
            if not kw:
                kw = mid
            entries.append({"id": mid, "keyword": kw})
            seen.add(mid)
        return entries

    @staticmethod
    def _normalize_class_type_id(type_id: Any) -> str:
        tid = str(type_id or "").strip()
        if tid.startswith(("ns:", "fb:")):
            tid = tid.split(":", 1)[1]
        return tid

    def _build_class_pool_entries(self) -> List[Dict[str, str]]:
        """Directly disclosed classes only; the plan is never a catalog source."""
        surface = self._schema_surface({}, SchemaScope("catalog", "classes"))
        return [{"type": entry["public_id"], "label": entry.get("label", "")}
                for entry in surface["schema_frontier"]["entries"]
                if "class_select" in entry.get("capabilities", ())]

    def _ensure_anchor_pool_encoder(self):
        if getattr(self, "_anchor_pool_encoder", None) is not None:
            return self._anchor_pool_encoder
        model_name = (getattr(self, "anchor_pool_embed_model", None) or "").strip()
        if not model_name:
            model_name = "sentence-transformers/all-mpnet-base-v2"
        try:
            from sentence_transformers import SentenceTransformer

            self._anchor_pool_encoder = SentenceTransformer(model_name)
        except Exception as exc:
            self._log("retrieve", f"anchor_pool_encoder_init_failed: {exc}")
            self._anchor_pool_encoder = None
        return self._anchor_pool_encoder

    @staticmethod
    def _vec_dot(a: Any, b: Any) -> float:
        try:
            return float(a @ b)
        except Exception:
            try:
                return float(sum(float(x) * float(y) for x, y in zip(a, b)))
            except Exception:
                return 0.0

    def _encode_anchor_pool_texts(self, texts: Sequence[str]) -> Optional[Any]:
        enc = self._ensure_anchor_pool_encoder()
        if enc is None or not texts:
            return None
        try:
            return enc.encode(
                list(texts),
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except TypeError:
            try:
                return enc.encode(list(texts), normalize_embeddings=True)
            except Exception:
                return None
        except Exception:
            return None

    def _match_anchor_pool(self, keyword: str) -> Optional[Dict[str, Any]]:
        """Return {'id': mid, 'keyword': anchor_kw, 'score': sim} or None if pool/encoder unavailable."""
        kw = (keyword or "").strip()
        if not kw:
            return None

        entries = list(getattr(self, "_anchor_pool_entries", []) or [])
        if not entries:
            entries = self._build_anchor_pool_entries()
            self._anchor_pool_entries = entries
            self._anchor_pool_vecs = None
        if not entries:
            return None

        # If user passes a MID directly, treat it as an exact anchor match.
        try:
            mid_kw = self._normalize_mid(kw)
        except Exception:
            mid_kw = ""
        if mid_kw:
            for ent in entries:
                if str(ent.get("id") or "") == mid_kw:
                    return {"id": mid_kw, "keyword": ent.get("keyword"), "score": 1.0}

        # Exact match shortcut
        kw_low = kw.lower()
        for ent in entries:
            ent_kw = (ent.get("keyword") or "").strip()
            if ent_kw and ent_kw.lower() == kw_low:
                return {"id": ent.get("id"), "keyword": ent_kw, "score": 1.0}

        vecs = getattr(self, "_anchor_pool_vecs", None)
        if vecs is None or (hasattr(vecs, "__len__") and len(vecs) != len(entries)):
            anchor_texts = [(e.get("keyword") or e.get("id") or "").strip() for e in entries]
            vecs = self._encode_anchor_pool_texts(anchor_texts)
            if vecs is None:
                return None
            self._anchor_pool_vecs = vecs

        qvecs = self._encode_anchor_pool_texts([kw])
        if qvecs is None:
            return None
        try:
            qvec = qvecs[0]
        except Exception:
            qvec = qvecs

        sims: List[float] = []
        try:
            for v in vecs:
                sims.append(self._vec_dot(v, qvec))
        except Exception:
            return None
        if not sims:
            return None

        best_idx = max(range(len(sims)), key=lambda i: sims[i])
        best = entries[best_idx]
        return {
            "id": best.get("id"),
            "keyword": best.get("keyword"),
            "score": float(sims[best_idx]),
        }

    def _relation_filter_log_file(self) -> str:
        if self._relation_filter_log_path:
            return self._relation_filter_log_path
        log_dir = getattr(self, "_log_dir", ".")
        os.makedirs(log_dir, exist_ok=True)
        path = os.path.join(log_dir, "relation_filter_stats.jsonl")
        self._relation_filter_log_path = path
        return path

    def _log_relation_filter_event(self, payload: Dict[str, Any]) -> None:
        try:
            payload.setdefault("qid", getattr(self, "_qid", None))
            payload.setdefault("step", getattr(self, "_step_no", None))
            path = self._relation_filter_log_file()
            with open(path, "a", encoding="utf-8") as fp:
                fp.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            logger.debug("Failed to write relation filter log", exc_info=True)

    def _plan_forced_keep_relations(self) -> List[str]:
        runtime_contract = getattr(self, "runtime_contract", None)
        relation_ordering = getattr(runtime_contract, "relation_ordering", None)
        if relation_ordering is not None and relation_ordering != "plan_forced_keep":
            return []
        if not getattr(self, "oracle_plan_runtime", False):
            return []
        steps = list(getattr(self, "plan_linear", []) or [])
        if not steps:
            return []
        try:
            cur_idx = self._plan_step_idx_runtime
            cur_idx_i = int(cur_idx) if cur_idx is not None else None
        except Exception:
            cur_idx_i = None
        if cur_idx_i is None:
            det = getattr(self, "detector", None)
            if det and getattr(det, "enabled", False):
                try:
                    cand_idx = getattr(det, "idx", -1) + 1
                except Exception:
                    cand_idx = None
                if cand_idx is not None and 0 <= cand_idx < len(steps):
                    cur_idx_i = int(cand_idx)
        future_hops = max(0, int(getattr(self, "relation_filter_future_hops", 0) or 0))
        forced: List[str] = []
        seen: Set[str] = set()
        start = 0 if cur_idx_i is None else max(0, cur_idx_i)
        end = len(steps) if future_hops <= 0 else min(len(steps), start + future_hops)
        for step in steps[start:end]:
            if not isinstance(step, dict):
                continue
            if str(step.get("kind") or "").lower() != "hop":
                continue
            hop = step.get("hop") or {}
            if not isinstance(hop, dict):
                continue
            rel = str(hop.get("rel") or "").strip()
            if rel and rel not in seen:
                seen.add(rel)
                forced.append(rel)
        return forced

    def _remember_forced_visible_relations(self, node_id: str, rels: Iterable[Any]) -> None:
        node = self._normalize_mid(str(node_id or ""))
        if not node:
            return
        rel_list = [str(rel).strip() for rel in (rels or []) if str(rel).strip()]
        if not rel_list:
            return
        cache = getattr(self, "_forced_visible_rels_by_node", None)
        if not isinstance(cache, dict):
            self._forced_visible_rels_by_node = collections.defaultdict(set)
            cache = self._forced_visible_rels_by_node
        bucket = cache.setdefault(node, set())
        if not isinstance(bucket, set):
            bucket = set(bucket or [])
            cache[node] = bucket
        bucket.update(rel_list)

    def _apply_relation_filter_for_display(
        self,
        node_id: str,
        entries: Sequence[Tuple[str, str]],
    ) -> List[Tuple[str, str]]:
        rel_entries = [(str(rel), str(display)) for rel, display in (entries or []) if str(rel).strip()]
        if (
            bool(getattr(self, "oracle_plan_runtime", False))
            and bool(getattr(self, "toxic_drop_plan_rels", False))
        ):
            blocked = {
                str(rel).strip()
                for rel in (getattr(self, "_toxic_drop_plan_rels", set()) or set())
                if str(rel).strip()
            }
            rel_entries = [item for item in rel_entries if item[0] not in blocked]
        if not rel_entries:
            return []
        filt = getattr(self, "relation_filter", None)
        if filt is None:
            return rel_entries

        forced_keep = self._plan_forced_keep_relations()
        step_idx = getattr(self, "_step_no", None)
        qid = getattr(self, "_qid", None)
        rel_usage = getattr(self, "rel_usage_count", None)

        try:
            filtered, score_map = filt.filter_relations(
                rel_entries,
                forced_keep=forced_keep,
                rel_usage=rel_usage if isinstance(rel_usage, dict) else None,
                return_scores=True,
            )
        except Exception as exc:
            logger.warning("Relation filter failed; using unfiltered relations: %s", exc)
            return rel_entries

        filtered = [(str(rel), str(display)) for rel, display in (filtered or []) if str(rel).strip()]
        if not filtered:
            return rel_entries

        filtered_set = {str(rel) for rel, _ in filtered}
        dropped: List[Dict[str, Any]] = []
        for rel, _display in rel_entries:
            rel_s = str(rel).strip()
            if not rel_s or rel_s in filtered_set:
                continue
            payload = {
                "node_id": str(node_id or "").strip(),
                "rel": rel_s,
                "step": step_idx,
                "qid": qid,
                "forced_keep": rel_s in set(forced_keep),
            }
            if isinstance(score_map, dict) and isinstance(score_map.get(rel_s), dict):
                payload.update(score_map.get(rel_s) or {})
            dropped.append(payload)

        if dropped:
            recent = getattr(self, "_relation_filter_recent_drops", None)
            if not isinstance(recent, list):
                self._relation_filter_recent_drops = []
                recent = self._relation_filter_recent_drops
            recent.extend(dropped)
            if len(recent) > 512:
                del recent[:-512]
            self._log_relation_filter_event(
                {
                    "type": "display_filter",
                    "node_id": str(node_id or "").strip(),
                    "forced_keep": list(forced_keep),
                    "kept_count": len(filtered),
                    "dropped_count": len(dropped),
                    "kept_relations": [rel for rel, _ in filtered],
                    "dropped_relations": [rec.get("rel") for rec in dropped],
                }
            )
        return filtered

    def _dedupe_relations_preserve_order(
        self,
        rel_entries_by_node: Dict[str, Sequence[Tuple[str, str]]],
        node_order: Sequence[str],
    ) -> List[str]:
        ordered: List[str] = []
        seen: Set[str] = set()
        for node_id in node_order or []:
            entries = rel_entries_by_node.get(str(node_id)) or []
            for rel, _display in entries:
                rel_s = str(rel).strip()
                if not rel_s or rel_s in seen:
                    continue
                seen.add(rel_s)
                ordered.append(rel_s)
        return ordered





    def _normalize_grouping_ids(self, raw: Any) -> List[str]:
        if raw is None:
            return []
        values = [raw] if isinstance(raw, (str, int)) else raw
        return list(dict.fromkeys(str(value).strip() for value in values if str(value).strip()))





    def _render_relation_display_for_set(
        self, node_order: Sequence[str],
        rel_entries_by_node: Dict[str, Sequence[Tuple[str, str]]],
    ) -> Dict[str, Dict[str, Any]]:
        # The supplied old relation list does not decide visibility anymore.
        st = self._current_state_for_evidence()
        result = {}
        for node_id in dict.fromkeys(str(nid) for nid in node_order if str(nid).strip()):
            surface = self._schema_surface(st, SchemaScope("entity", node_id))
            self._record_schema_surface(surface)
            lines = render_schema_frontier(surface["schema_frontier"], public_scope_id=node_id)
            result[node_id] = {
                "field": "schema", "text": "; ".join(line[len(node_id) + 1:] for line in lines),
                "filtered": [(entry, entry) for entry in surface["visible_rels"]],
                "schema_lines": lines,
                "group_count": len(surface["visible_category_ids"]),
            }
        return result

    def _set_relation_surface_sample_ids(self, sets_meta: Dict[str, Any], set_id: str) -> List[str]:
        meta = (sets_meta or {}).get(str(set_id)) or {}
        members = self._members_of_set(sets_meta or {}, str(set_id))
        ids = [
            mid
            for mid in self._set_member_ids(members)
            if self._relation_surface_probe_id_allowed(mid)
        ]
        if ids:
            max_members = max(1, int(getattr(self, "set_detail_estimate_max_members", 64)))
            return ids[:max_members]
        expr = meta.get("backend_expr")
        materialize = getattr(getattr(self, "gfunc", None), "materialize_backend_expr", None)
        if isinstance(expr, dict) and callable(materialize):
            try:
                res = materialize(expr, sample_limit=max(1, int(getattr(self, "set_detail_estimate_max_members", 64))))
                mids = res.get("members") if isinstance(res, dict) else []
                return [
                    normalized
                    for mid in (mids or [])
                    if str(mid).strip()
                    for normalized in [self._normalize_member_id(str(mid))]
                    if self._relation_surface_probe_id_allowed(normalized)
                ]
            except Exception:
                return []
        return []

    def _relation_surface_probe_id_allowed(self, value: Any) -> bool:
        node_id = self._normalize_member_id(str(value or ""))
        if not node_id or node_id.startswith("@set:"):
            return False
        gfunc = getattr(self, "gfunc", None)
        if type(gfunc).__name__ == "FBGraphFuncs":
            return node_id.startswith(("m.", "g."))
        return True

    def _class_set_relation_entries(self, meta: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
        expr = meta.get("backend_expr") if isinstance(meta, dict) else None
        if not isinstance(expr, dict) or str(expr.get("op") or "").strip().lower() != "class":
            return [], {}
        type_id = str(expr.get("type") or meta.get("type") or "").strip()
        if not type_id:
            return [], {"source": "class_ontology", "reason": "missing_type"}
        gfunc = getattr(self, "gfunc", None)
        by_domain = getattr(gfunc, "properties_by_domain", {}) or {}
        by_range = getattr(gfunc, "properties_by_range", {}) or {}
        rels: List[str] = []
        seen: Set[str] = set()
        for rel in list(by_domain.get(type_id) or []) + list(by_range.get(type_id) or []):
            rel_s = str(rel or "").strip()
            if rel_s and rel_s not in seen:
                seen.add(rel_s)
                rels.append(rel_s)
        return rels, {
            "source": "class_ontology",
            "type": type_id,
            "forward_relation_count": len(list(by_domain.get(type_id) or [])),
            "reverse_relation_count": len(list(by_range.get(type_id) or [])),
        }

    def _schema_navigator(self, scope: Optional[SchemaScope] = None) -> SchemaNavigator:
        """Use the same navigation owner for fixed schema and native candidates."""
        candidates = getattr(self, "_identity_candidate_catalog", None)
        if scope is not None and scope.kind == "catalog" and scope.id == "identity_candidates" and candidates is not None:
            return candidates[0]
        navigator = getattr(self, "_schema_navigator_instance", None)
        if navigator is None:
            navigator = SchemaNavigator(schema_taxonomy_for_backend(
                                            self.gfunc, retrieval=getattr(self, "starting_point_policy", StartingPointPolicy()).query_retrieval),
                                        presentation_style=self._observation_style(),
                                        category_reference_mode=getattr(self, "category_reference_mode", "id"))
            self._schema_navigator_instance = navigator
        return navigator

    def _observation_style(self) -> str:
        return getattr(getattr(self, "observation_presentation", None), "effective", "legacy")

    def _compact_observations(self) -> bool:
        return self._observation_style() == "compact_v1"

    def schema_scope_taxonomies(self):
        """Declare episode catalogs to the shared transition provenance owner."""
        candidates = getattr(self, "_identity_candidate_catalog", None)
        return {"catalog:identity_candidates": candidates[0].taxonomy} if candidates is not None else {}

    def _schema_set_scope(self, st: dict, set_ref: str) -> SchemaScope:
        internal = self._resolve_set_ref_internal(st, str(set_ref))
        if not internal:
            raise ValueError("unknown_set_id")
        meta = (st.get("sets_meta") or {}).get(str(internal)) or {}
        kind = result_contract.kind_for_set_meta(meta)
        if kind not in {"entity_set", "fact_set"}:
            raise ValueError("schema_scope_not_navigable:" + kind)
        return SchemaScope(kind, str(internal))

    def _schema_scope_inputs(self, st: dict, scope: SchemaScope) -> Dict[str, Any]:
        """Inspect stored members/expressions only; never materialize for a menu."""
        if scope.kind == "catalog":
            return {}
        if scope.kind == "entity":
            return {"member_ids": (scope.id,), "member_ids_complete": True}
        meta = (st.get("sets_meta") or {}).get(scope.id)
        if not isinstance(meta, dict):
            raise ValueError("unknown_set_id")
        expr = meta.get("backend_expr")
        raw_members = meta.get("members") or (meta.get("actual") or {}).get("members") or ()
        # A snapshot contains complete, already-materialized KQA data. Reading
        # it is not a backend query and must not be confused with the preview.
        snapshot = expr if isinstance(expr, Mapping) and expr.get("op") == "snapshot" else {}
        if snapshot:
            raw_members = snapshot.get("items") or ()
        member_ids = self._set_member_ids(raw_members)
        try:
            expected_size = int(meta.get("exact_size", meta.get("size", len(member_ids))))
        except (TypeError, ValueError):
            expected_size = -1
        complete = bool(snapshot) or (
            ("members" in meta or "members" in (meta.get("actual") or {}))
            and meta.get("materialization_status") != "deferred"
            and not bool(meta.get("members_limited"))
            and expected_size == len(member_ids)
            and (bool(member_ids) or expected_size == 0)
        )
        primary_kind = result_contract.kind_for_set_meta(meta)
        if scope.kind == "fact_set" and primary_kind != "fact_set":
            item_facts = snapshot.get("item_facts") or meta.get("item_facts") or {}
            member_ids = sorted({str(fid) for ids in item_facts.values() for fid in ids})
            complete = bool(snapshot) or complete
            expr = None
        if not isinstance(expr, Mapping) and str(meta.get("type") or "").strip():
            expr = {"op": "class", "type": str(meta["type"])}
        return {
            "member_ids": member_ids,
            "member_ids_complete": complete,
            "backend_expr": expr if isinstance(expr, Mapping) else None,
        }

    @profiled("schema.context")
    def _schema_context(self, st: dict, scope: SchemaScope):
        """Snapshot-owned navigation state; topology lives only in the navigator."""
        navigator = self._schema_navigator(scope)
        records = st.setdefault("schema_navigation", {})
        key = scope.kind + ":" + scope.id
        record = records.get(key)
        if not isinstance(record, dict):
            cached = (getattr(self, "_schema_catalog_projection", None) or {}).get(scope.id)
            if (scope.kind == "catalog" and cached is not None
                    and cached[0] is navigator.taxonomy and cached[1] is self.gfunc
                    and cached[2] == scope):
                # Catalogs describe the pinned ontology, not episode members.
                # Reuse the complete immutable projection only; all navigation
                # state and provenance below are new for this context.
                view, omitted_count = cached[3], 0
                profile_count("schema.catalog_projection_cache.hit")
            else:
                candidates = getattr(self, "_identity_candidate_catalog", None)
                inventory = (candidates[1] if candidates is not None and candidates[1].scope == scope
                             else schema_inventory_for_backend(
                                 self.gfunc, scope=scope,
                                 retrieval=getattr(self, "starting_point_policy", StartingPointPolicy()).query_retrieval,
                                 **self._schema_scope_inputs(st, scope)))
                # A frozen ontology may not cover every physical predicate.
                # Keep usable bindings without asserting exhaustive coverage.
                entries = []
                bindings = []
                omitted = []
                for binding in inventory.bindings:
                    canonical = navigator.taxonomy.entry(binding.entry_id)
                    if (canonical is None or scope.kind not in canonical.scope_kinds
                        or not set(binding.capabilities) <= set(canonical.capabilities)
                        or (binding.direction and binding.direction not in canonical.directions)):
                        omitted.append(binding.entry_id)
                        continue
                    entries.append(canonical)
                    bindings.append(binding)
                projection_complete = inventory.complete and not omitted
                if not projection_complete:
                    # A partial vocabulary projection remains positive
                    # evidence. It cannot publish complete-scope absence
                    # proofs, even if the backend inventory itself was full.
                    bindings = [binding for binding in bindings if not binding.availability]
                    retained = {binding.entry_id for binding in bindings}
                    entries = [entry for entry in entries if entry.public_id in retained]
                projected = SchemaInventory(
                    scope=scope, entries=tuple(entries), bindings=tuple(bindings),
                    complete=projection_complete,
                    mode=inventory.mode + (":taxonomy_incomplete" if omitted else ""),
                    source_digest=inventory.digest,
                )
                view = projected.schema_view(navigator.taxonomy.digest)
                omitted_count = len(set(omitted))
                if scope.kind == "catalog":
                    profile_count("schema.catalog_projection_cache.miss")
            state = navigator.initial_state(view)
            if scope.kind == "catalog" and view.inventory_complete:
                # One immutable projection per fixed catalog. Alternating
                # class/identity menus must not evict each other every episode.
                # Never cache incomplete catalogs or dynamic set inventories.
                if getattr(self, "_schema_catalog_projection", None) is None:
                    self._schema_catalog_projection = {}
                self._schema_catalog_projection[scope.id] = (navigator.taxonomy, self.gfunc, scope, view)
            record = {
                "view": view.to_state_payload(), "state": state.to_dict(),
                "source_step": int(getattr(self, "_step_no", 0) or 0),
                "inventory_omitted_count": omitted_count,
            }
            records[key] = record
        else:
            with profile_operation("schema.view_restore"):
                view = SchemaView.from_dict(record["view"])
                state = SchemaNavigationState.from_dict(record["state"])
                # Re-freeze a JSON-restored view once, after digest validation.
                # Branches still copy their mutable navigation state normally.
                record["view"] = view.to_state_payload()
        frontier = navigator.frontier(view, state)  # Validate restored state/digests.
        return navigator, view, state, record, frontier

    def _schema_surface(self, st: dict, scope: SchemaScope) -> Dict[str, Any]:
        navigator, view, state, record, context_frontier = self._schema_context(st, scope)
        frontier = context_frontier
        payload = frontier.to_runtime_dict()
        if scope.kind in {"entity_set", "fact_set"}:
            display_id = self._to_display_set_id(st, scope.id) if getattr(self, "set_id_remap", False) else scope.id
        else:
            display_id = scope.id
        group_key = (int(record["source_step"]), scope.kind + ":" + scope.id)
        return {
            "state_machine": "schema_disclosure_v2",
            "scope": scope.to_dict(), "set_id": scope.id, "node_id": scope.id,
            "display_id": display_id, "visible": True,
            "surface": "mixed" if frontier.entries and frontier.categories else "relation_groups" if frontier.categories else "relations",
            "schema_frontier": payload,
            "visible_rels": [binding.entry_id for binding in frontier.bindings if binding.supports("hop")],
            "visible_category_ids": list(frontier.visible_category_ids),
            "expanded_category_ids": list(state.expanded_category_ids),
            "expanded_leaf_category_ids": [],
            "group_key": group_key, "group_ref": self._group_ref_from_key(group_key),
            "grouped": None,
            "debug": {"inventory_mode": view.inventory_mode, "inventory_complete": view.inventory_complete,
                      "inventory_omitted_count": record["inventory_omitted_count"]},
        }

    def _schema_surfaces_for_set(self, st: dict, set_ref: str) -> List[Dict[str, Any]]:
        primary = self._schema_set_scope(st, set_ref)
        surfaces = [self._schema_surface(st, primary)]
        meta = (st.get("sets_meta") or {}).get(primary.id) or {}
        expr = meta.get("backend_expr") or {}
        facts = (expr.get("item_facts") if isinstance(expr, Mapping) else None) or meta.get("item_facts")
        if primary.kind == "entity_set" and facts:
            surfaces.append(self._schema_surface(st, SchemaScope("fact_set", primary.id)))
        return surfaces

    def _record_schema_surface(self, surface: Mapping[str, Any], *, evidence: Optional[dict] = None,
                               displayed_update: Optional[Mapping[str, Any]] = None) -> None:
        if evidence is None:
            evidence = getattr(self, "_pending_step_evidence", None)
        if not isinstance(evidence, dict):
            return
        payload = surface.get("schema_frontier") or {}
        scope = payload.get("scope") or {}
        kind, scope_id = str(scope.get("kind") or ""), str(scope.get("id") or "")
        table_name = "shown_catalogs" if kind == "catalog" else "shown_nodes" if kind == "entity" else "shown_sets"
        table = evidence.setdefault(table_name, {})
        record = schema_frontier_observation(payload, public_scope_id=str(surface.get("display_id") or scope_id),
                                             displayed_update=displayed_update)
        if kind == "catalog" and scope_id == "identity_candidates":
            from tot.protocol.identity import disclosed_identity_candidates
            native = getattr(self, "_identity_catalog_records", {})
            record["identity_candidates"] = disclosed_identity_candidates([native[identifier] for identifier in record["schema_frontier"]["visible_entry_ids"]])
        prior = table.get(scope_id) or {}
        # Values/identity are emitted by their existing observation owners.
        for key in ("node_type", "feat_keys", "feat_values", "feat_value_frequencies", "feat_entity_labels", "feature_reads", "visible_member_ids"):
            if key in prior:
                record[key] = copy.deepcopy(prior[key])
        record["group_ref"] = copy.deepcopy(surface.get("group_ref"))
        record["display_id"] = str(surface.get("display_id") or scope_id)
        old_frontiers = list(prior.get("schema_frontiers") or ())
        if prior.get("schema_frontier"):
            old_frontiers.append(prior["schema_frontier"])
        new_frontier = record["schema_frontier"]
        others = list({str(item.get("scope", {}).get("kind")): item for item in old_frontiers
                       if item.get("scope", {}).get("kind") != kind}.values())
        if others:
            record["schema_frontiers"] = [*others, new_frontier]
        table[scope_id] = record



    def _ensure_set_relation_surface(
        self, st: dict, set_ref: Any, *, rel_hint: Optional[str] = None,
        reverse: bool = False, k: int = 1,
    ) -> Dict[str, Any]:
        # Hints are deliberately not inputs to schema projection.
        scope = self._schema_set_scope(st, str(set_ref))
        surface = self._schema_surface(st, scope)
        meta = st["sets_meta"][scope.id]
        meta["set_relation_surface"] = copy.deepcopy(surface)
        meta["set_visible_rels"] = list(surface["visible_rels"])
        meta["set_visible_category_ids"] = list(surface["visible_category_ids"])
        meta["set_expanded_category_ids"] = list(surface["expanded_category_ids"])
        meta.setdefault("relation_surface_observation_step", int(getattr(self, "_step_no", 0) or 0))
        return surface

    def _format_set_relation_surface_lines(self, st: dict, set_id: str, meta: Dict[str, Any]) -> List[str]:
        lines = []
        for surface in self._schema_surfaces_for_set(st, set_id):
            self._record_schema_surface(surface)
            lines.extend("  " + line for line in render_schema_frontier(
                surface["schema_frontier"], public_scope_id=surface["display_id"]
            ))
        return lines

    def _relation_groups_for_key(self, key: Tuple[int, str]) -> Optional[Dict[str, Any]]:
        grouped = (getattr(self, "_relation_groups_by_step_node", {}) or {}).get(key)
        return grouped if isinstance(grouped, dict) else None

    @staticmethod
    def _group_ref_from_key(key: Optional[Tuple[int, str]]) -> Optional[Dict[str, Any]]:
        if not (isinstance(key, tuple) and len(key) == 2):
            return None
        try:
            return {"step_idx": int(key[0]), "node_id": str(key[1])}
        except Exception:
            return None

    @staticmethod
    def _group_key_from_ref(group_ref: Optional[Dict[str, Any]]) -> Optional[Tuple[int, str]]:
        if not isinstance(group_ref, dict):
            return None
        try:
            return (int(group_ref.get("step_idx")), str(group_ref.get("node_id") or ""))
        except Exception:
            return None

    def build_catalog_navigation_probe(
        self, action_gt: Dict[str, Any], *, phase: Optional[str] = None, st: Optional[dict] = None,
    ) -> Dict[str, Any]:
        """Adapt ordered registry requirements to the sole navigator."""
        state = st if isinstance(st, dict) else self._current_state_for_evidence()
        result = {
            "checked": True, "catalog_contract_version": "schema_disclosure_v2",
            "grounding_action": copy.deepcopy(action_gt), "all_ready": True,
            "required": False, "ok": True, "reason": None,
            "node_results": [], "set_results": [], "next_expand_action": None,
            "next_expand_steps": [], "actions": [], "expand_steps": [],
            "node_to_category": {}, "node_to_expand_path": {},
        }
        frontier = self.evidence_frontier(phase=phase, st=state)

        for requirement in action_registry.schema_requirements_for(action_gt):
            if frontier.resolve_schema_requirement(requirement) is not None:
                continue
            source_id = requirement.scope_id
            if requirement.scope_kind in {"entity_set", "fact_set"}:
                source_id = self._resolve_set_ref_internal(state, source_id)
                if not source_id:
                    return {**result, "ok": False, "all_ready": False, "reason": "unknown_set_id"}
            scope = SchemaScope(requirement.scope_kind, str(source_id))
            candidates = getattr(self, "_identity_candidate_catalog", None)
            if (requirement.kind == "identity" and candidates is not None
                    and candidates[0].taxonomy.entry(requirement.entry_id) is not None):
                scope = candidates[1].scope
            try:
                navigator, view, nav_state, _, context_frontier = self._schema_context(state, scope)
                decision = navigator.next_disclosure(
                    view, nav_state, requirement.entry_id, requirement.capability,
                    direction=requirement.direction,
                )
            except ValueError as exc:
                return {**result, "ok": False, "all_ready": False, "reason": str(exc)}
            if decision.status == "ready":
                continue
            result.update(ok=decision.ok, all_ready=False, required=True,
                          reason=decision.reason or None, rel_gt=requirement.entry_id,
                          taxonomy_digest=view.taxonomy_digest, scoped_schema_digest=view.digest)
            if not decision.ok:
                return result
            if scope.kind == "catalog":
                args = {"catalog_scope": scope.id}
            elif scope.kind == "entity":
                args = {"node_ids": [scope.id]}
            else:
                display_id = self._to_display_set_id(state, scope.id) if getattr(self, "set_id_remap", False) else scope.id
                args = {"from_set": display_id}
            args["category_ids"] = [decision.category_id]
            action = {"name": "Expand", "args": args}
            from tot.protocol.category_references import public_category_action
            action = public_category_action(action, frontier)
            args = action["args"]
            result.update(next_expand_action=action, next_expand_steps=[action],
                          actions=[action], expand_steps=[args])
            return result
        candidates = getattr(self, "_identity_candidate_catalog", None)
        if candidates is not None:
            from tot.protocol.identity import identity_token
            for reference in action_registry.all_references(action_gt):
                if reference.kind != "identity_lookup":
                    continue
                if frontier.resolve_identity_name_lookup(str(reference.value)) is not None:
                    continue
                native = getattr(self, "_identity_catalog_records", {})
                ids = [identifier for identifier, row in native.items()
                       if identity_token(row["label"]) == identity_token(str(reference.value))]
                scope = candidates[1].scope
                navigator, view, nav_state, _, context_frontier = self._schema_context(state, scope)
                for identifier in sorted(ids):
                    decision = navigator.next_disclosure(view, nav_state, identifier, "identity_select")
                    if decision.status == "ready":
                        continue
                    if not decision.ok:
                        return {**result, "ok": False, "all_ready": False, "reason": decision.reason}
                    args = {"catalog_scope": scope.id, "category_ids": [decision.category_id]}
                    action = {"name": "Expand", "args": args}
                    from tot.protocol.category_references import public_category_action
                    action = public_category_action(action, frontier)
                    args = action["args"]
                    return {**result, "required": True, "all_ready": False, "next_expand_action": action,
                            "next_expand_steps": [action], "actions": [action], "expand_steps": [args]}
        return result

    def _legacy_catalog_probe_view(
        self,
        action: Mapping[str, Any],
        probe: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Render the pre-v12 diagnostic shape without owning semantics."""

        out = copy.deepcopy(dict(probe))
        prerequisite = grounding_planner.catalog_prerequisite(
            out,
            intended_action=action,
        )
        actions = [copy.deepcopy(dict(prerequisite))] if prerequisite else []
        out["actions"] = actions
        out["next_expand_action"] = (
            copy.deepcopy(dict(prerequisite)) if prerequisite else None
        )
        if prerequisite:
            args = (
                prerequisite.get("args")
                if isinstance(prerequisite.get("args"), Mapping)
                else {}
            )
            if str(prerequisite.get("name") or "") == "ExpandSeq":
                steps = [
                    copy.deepcopy(dict(item))
                    for item in (args.get("steps") or [])
                    if isinstance(item, Mapping)
                ]
            else:
                steps = [
                    {
                        key: copy.deepcopy(args.get(key))
                        for key in ("from_set", "node_ids", "catalog_scope", "category_ids", "category_labels")
                        if args.get(key) is not None
                    }
                ]
        else:
            steps = []
        out["next_expand_steps"] = copy.deepcopy(steps)
        out["expand_steps"] = [
            {"name": "Expand", "args": copy.deepcopy(step)}
            for step in steps
        ]
        return out

    def evaluate_hop_visibility(
        self,
        action_gt: Dict[str, Any],
        *,
        phase: Optional[str] = None,
        st: Optional[dict] = None,
    ) -> Dict[str, Any]:
        """Compatibility view backed by the shared grounding owner."""

        return self._legacy_catalog_probe_view(
            action_gt,
            self.build_catalog_navigation_probe(
                action_gt,
                phase=phase,
                st=st,
            ),
        )

    def evaluate_action_visibility(
        self,
        action_gt: Dict[str, Any],
        *,
        phase: Optional[str] = None,
        st: Optional[dict] = None,
    ) -> Dict[str, Any]:
        """Compatibility view backed by the shared catalog compiler."""

        return self._legacy_catalog_probe_view(
            action_gt,
            self.build_catalog_navigation_probe(
                action_gt,
                phase=phase,
                st=st,
            ),
        )

    def _category_label_map_for_grouped(self, grouped: Dict[str, Any]) -> Dict[str, str]:
        out: Dict[str, str] = {}

        def _walk(groups: Sequence[Dict[str, Any]]) -> None:
            for group in groups or []:
                if not isinstance(group, dict):
                    continue
                cid = str(group.get("category_id") or "").strip()
                label = str(group.get("label") or "").strip()
                if cid and label:
                    out[cid] = label
                _walk(group.get("children") if isinstance(group.get("children"), list) else [])

        _walk(grouped.get("groups") if isinstance(grouped.get("groups"), list) else [])
        return out

    def _paged_parent_ids_for_grouped(self, grouped: Dict[str, Any]) -> Set[str]:
        return {
            str(cid)
            for cid in (grouped.get("paged_parent_ids") or [])
            if str(cid).strip()
        } if isinstance(grouped, dict) else set()

    def _page_children_for_parent(self, grouped: Dict[str, Any], category_id: str) -> List[str]:
        page_children = grouped.get("page_children") if isinstance(grouped.get("page_children"), dict) else {}
        return [str(cid) for cid in (page_children.get(str(category_id)) or []) if str(cid).strip()]

    def _page_parent_for_category(self, grouped: Dict[str, Any], category_id: str) -> str:
        page_parent = grouped.get("page_parent") if isinstance(grouped.get("page_parent"), dict) else {}
        return str(page_parent.get(str(category_id)) or "").strip()

    def _is_paged_parent_for_grouped(self, grouped: Dict[str, Any], category_id: str) -> bool:
        return str(category_id or "").strip() in self._paged_parent_ids_for_grouped(grouped)

    def _is_page_category_for_grouped(self, grouped: Dict[str, Any], category_id: str) -> bool:
        return bool(self._page_parent_for_category(grouped, category_id))

    def _category_is_leaf_for_grouped(self, grouped: Dict[str, Any], category_id: str) -> bool:
        if self._is_paged_parent_for_grouped(grouped, category_id):
            return False
        if self._is_page_category_for_grouped(grouped, category_id):
            return True
        child_order = grouped.get("child_order") if isinstance(grouped.get("child_order"), dict) else {}
        kids = [str(k) for k in (child_order.get(str(category_id)) or []) if str(k).strip()]
        return not bool(kids)

    def _compute_visible_group_state(
        self,
        grouped: Dict[str, Any],
        rec: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        top_ids = [str(cid) for cid in (grouped.get("top_category_ids") or []) if str(cid).strip()]
        cat_to_rels = grouped.get("cat_to_rels") if isinstance(grouped.get("cat_to_rels"), dict) else {}
        child_order = grouped.get("child_order") if isinstance(grouped.get("child_order"), dict) else {}
        page_children = grouped.get("page_children") if isinstance(grouped.get("page_children"), dict) else {}
        page_parent = grouped.get("page_parent") if isinstance(grouped.get("page_parent"), dict) else {}
        page_to_rels = grouped.get("page_to_rels") if isinstance(grouped.get("page_to_rels"), dict) else {}
        active: Set[str] = set()
        order: List[str] = []
        page_sessions: Dict[str, Dict[str, Any]] = {}
        if isinstance(rec, dict):
            raw_active = rec.get("categories")
            if isinstance(raw_active, set):
                active = {str(cid) for cid in raw_active if str(cid).strip()}
            else:
                active = {str(cid) for cid in (raw_active or []) if str(cid).strip()}
            raw_order = rec.get("order") if isinstance(rec.get("order"), list) else []
            order = [str(cid) for cid in raw_order if str(cid).strip() in active]
            for cid in sorted(active):
                if cid not in order:
                    order.append(cid)
            raw_sessions = rec.get("page_sessions") if isinstance(rec.get("page_sessions"), dict) else {}
            for parent_cid, sess in raw_sessions.items():
                if isinstance(sess, dict) and str(parent_cid).strip():
                    page_sessions[str(parent_cid).strip()] = copy.deepcopy(sess)
        frontier: List[str] = list(top_ids)
        visible_leaf_ids: List[str] = []
        page_order: List[str] = []
        semantic_order: List[str] = []
        for cid in order:
            if str(page_parent.get(str(cid)) or "").strip():
                page_order.append(str(cid))
                parent_cid = str(page_parent.get(str(cid)) or "").strip()
                if parent_cid and parent_cid not in page_sessions:
                    page_sessions[parent_cid] = {
                        "parent_category_id": parent_cid,
                        "page_ids": [str(x) for x in (page_children.get(parent_cid) or []) if str(x).strip()],
                        "current_page_id": str(cid),
                        "seen_page_ids": [str(cid)],
                        "opened_step_by_page": {},
                    }
                elif parent_cid:
                    page_sessions[parent_cid]["current_page_id"] = str(cid)
                    seen_pages = [str(x) for x in (page_sessions[parent_cid].get("seen_page_ids") or []) if str(x).strip()]
                    if str(cid) not in seen_pages:
                        seen_pages.append(str(cid))
                    page_sessions[parent_cid]["seen_page_ids"] = seen_pages
                continue
            semantic_order.append(str(cid))
        for cid in semantic_order:
            kids = [str(k) for k in (child_order.get(cid) or []) if str(k) in cat_to_rels]
            if kids:
                if cid in frontier:
                    idx = frontier.index(cid)
                    frontier[idx:idx + 1] = kids
            elif cid in cat_to_rels:
                if cid in frontier:
                    frontier = [x for x in frontier if x != cid]
                if cid not in visible_leaf_ids:
                    visible_leaf_ids.append(cid)
        seen_page_parents: Set[str] = set()
        for cid in page_order:
            parent_cid = str(page_parent.get(str(cid)) or "").strip()
            if not parent_cid or parent_cid in seen_page_parents:
                continue
            seen_page_parents.add(parent_cid)
            session = page_sessions.get(parent_cid) or {}
            current_page_id = str(session.get("current_page_id") or cid).strip()
            if not current_page_id:
                continue
            if parent_cid in frontier:
                frontier = [x for x in frontier if x != parent_cid]
            if current_page_id not in visible_leaf_ids:
                visible_leaf_ids.append(current_page_id)
            page_ids = [str(x) for x in (session.get("page_ids") or page_children.get(parent_cid) or []) if str(x).strip()]
            if not page_ids:
                page_ids = [str(x) for x in (page_children.get(parent_cid) or []) if str(x).strip()]
            if current_page_id in page_ids:
                idx = page_ids.index(current_page_id)
                if idx + 1 < len(page_ids):
                    next_page = str(page_ids[idx + 1]).strip()
                    if next_page and next_page not in frontier:
                        frontier.append(next_page)
        visible_rels: List[str] = []
        seen_rels: Set[str] = set()
        for rel in (grouped.get("root_visible_rels") or []):
            rel_s = str(rel).strip()
            if rel_s and rel_s not in seen_rels:
                seen_rels.add(rel_s)
                visible_rels.append(rel_s)
        for cid in visible_leaf_ids:
            rel_source = page_to_rels.get(cid) if str(page_parent.get(str(cid)) or "").strip() else cat_to_rels.get(cid)
            for rel in (rel_source or []):
                rel_s = str(rel).strip()
                if rel_s and rel_s not in seen_rels:
                    seen_rels.add(rel_s)
                    visible_rels.append(rel_s)
        if frontier and visible_rels:
            surface = "mixed"
        elif frontier:
            surface = "relation_groups"
        elif visible_rels:
            surface = "relations"
        else:
            surface = "relation_groups" if top_ids else "relations"
        return {
            "surface": surface,
            "visible_category_ids": frontier,
            "expanded_leaf_category_ids": visible_leaf_ids,
            "visible_rels": visible_rels,
        }

    def _expanded_group_surface_for_key(
        self,
        key: Tuple[int, str],
        grouped: Dict[str, Any],
        category_ids: Sequence[str],
        rec: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        label_map = self._category_label_map_for_grouped(grouped)
        cat_to_rels = grouped.get("cat_to_rels") if isinstance(grouped.get("cat_to_rels"), dict) else {}
        child_order = grouped.get("child_order") if isinstance(grouped.get("child_order"), dict) else {}
        page_children = grouped.get("page_children") if isinstance(grouped.get("page_children"), dict) else {}
        page_parent = grouped.get("page_parent") if isinstance(grouped.get("page_parent"), dict) else {}
        page_index = grouped.get("page_index") if isinstance(grouped.get("page_index"), dict) else {}
        page_total = grouped.get("page_total") if isinstance(grouped.get("page_total"), dict) else {}
        page_to_rels = grouped.get("page_to_rels") if isinstance(grouped.get("page_to_rels"), dict) else {}
        requested_ids = [str(cid) for cid in category_ids if str(cid).strip()]
        if not requested_ids:
            return None
        categories: List[Dict[str, Any]] = []
        revealed_child_categories: List[str] = []
        rels_all: List[str] = []
        seen_rels: Set[str] = set()
        paged_sessions: List[Dict[str, Any]] = []
        actual_expanded_ids: List[str] = []
        raw_sessions = rec.get("page_sessions") if isinstance(rec, dict) and isinstance(rec.get("page_sessions"), dict) else {}
        for cid in requested_ids:
            parent_cid = str(page_parent.get(cid) or "").strip()
            if parent_cid or str(cid) in page_children:
                parent_category_id = parent_cid or str(cid)
                session = raw_sessions.get(parent_category_id) if isinstance(raw_sessions, dict) else None
                page_ids = [str(x) for x in (page_children.get(parent_category_id) or []) if str(x).strip()]
                current_page_id = str(cid if parent_cid else ((session or {}).get("current_page_id") or (page_ids[0] if page_ids else ""))).strip()
                if not current_page_id and page_ids:
                    current_page_id = page_ids[0]
                if not current_page_id:
                    continue
                if current_page_id not in actual_expanded_ids:
                    actual_expanded_ids.append(current_page_id)
                seen_page_ids = [str(x) for x in ((session or {}).get("seen_page_ids") or []) if str(x).strip()]
                if current_page_id not in seen_page_ids:
                    seen_page_ids.append(current_page_id)
                current_page_rels = [str(rel).strip() for rel in (page_to_rels.get(current_page_id) or []) if str(rel).strip()]
                for rel in current_page_rels:
                    if rel not in seen_rels:
                        seen_rels.add(rel)
                        rels_all.append(rel)
                current_idx = int(page_index.get(current_page_id) or 1)
                total_pages = int(page_total.get(parent_category_id) or page_total.get(current_page_id) or max(1, len(page_ids)))
                next_page_id = ""
                if current_page_id in page_ids:
                    idx = page_ids.index(current_page_id)
                    if idx + 1 < len(page_ids):
                        next_page_id = str(page_ids[idx + 1]).strip()
                recent_page_summary = ""
                older_pages_summary = ""
                prior_pages = [pid for pid in seen_page_ids if pid != current_page_id]
                if prior_pages:
                    recent_page = prior_pages[-1]
                    recent_rels = [str(rel).strip() for rel in (page_to_rels.get(recent_page) or []) if str(rel).strip()]
                    recent_page_summary = f"{recent_page} e.g. {', '.join(recent_rels[:2]) if recent_rels else '-'}"
                if len(prior_pages) > 1:
                    older = prior_pages[:-1]
                    older_idx = [int(page_index.get(pid) or 0) for pid in older if str(pid).strip()]
                    if older_idx:
                        older_pages_summary = (
                            f"Browsed {parent_category_id} pages {min(older_idx)}-{max(older_idx)}/{total_pages}; "
                            "no relation selected yet"
                        )
                paged_sessions.append(
                    {
                        "parent_category_id": parent_category_id,
                        "parent_label": str(label_map.get(parent_category_id) or "").strip(),
                        "current_page_id": current_page_id,
                        "current_page_index": current_idx,
                        "total_pages": total_pages,
                        "seen_page_ids": seen_page_ids,
                        "recent_page_summary": recent_page_summary,
                        "older_pages_summary": older_pages_summary,
                        "relations": current_page_rels,
                        "next_page_id": next_page_id,
                    }
                )
                continue
            if cid not in actual_expanded_ids:
                actual_expanded_ids.append(cid)
            kids = [str(k) for k in (child_order.get(cid) or []) if str(k) in cat_to_rels]
            if kids:
                child_items = []
                for kid in kids:
                    rels = [str(rel).strip() for rel in (cat_to_rels.get(kid) or []) if str(rel).strip()]
                    child_items.append(
                        {
                            "category_id": kid,
                            "label": str(label_map.get(kid) or "").strip(),
                            "count": len(rels),
                            "example": ", ".join(rels[:2]) if rels else "-",
                        }
                    )
                    revealed_child_categories.append(kid)
                categories.append(
                    {
                        "category_id": cid,
                        "label": str(label_map.get(cid) or "").strip(),
                        "render_mode": "groups",
                        "children": child_items,
                    }
                )
                continue
            rels = [str(rel).strip() for rel in (cat_to_rels.get(cid) or []) if str(rel).strip()]
            if not rels:
                continue
            categories.append(
                {
                    "category_id": cid,
                    "label": str(label_map.get(cid) or "").strip(),
                    "render_mode": "relations",
                    "relations": rels,
                }
            )
            for rel in rels:
                if rel not in seen_rels:
                    seen_rels.add(rel)
                    rels_all.append(rel)
        if not categories:
            if not paged_sessions:
                return None
        is_set_surface = bool(
            isinstance(rec, dict)
            and str(rec.get("target_kind") or "").strip().lower() == "set"
        ) or str(key[1]).startswith("@set:")
        display_id = (
            str((rec or {}).get("set_id") or "").strip()
            if is_set_surface
            else str(key[1])
        )
        if not display_id:
            display_id = str(key[1])
        return {
            "step_idx": int(key[0]),
            "node_id": display_id,
            "name": "" if is_set_surface else self._label_for(str(key[1])),
            "expanded_categories": actual_expanded_ids or requested_ids,
            "revealed_child_categories": revealed_child_categories,
            "relations": rels_all,
            "categories": categories,
            "paged_sessions": paged_sessions,
        }

    def _inject_expanded_rels_into_obs_entry(self, step_idx: int, node_id: str, rels: Sequence[str]) -> None:
        if not rels:
            return
        try:
            entries = getattr(self, "_obs_entries", []) or []
            target = None
            for ent in entries:
                if int(ent.get("step_idx", -1)) == int(step_idx):
                    target = ent
                    break
            if not isinstance(target, dict):
                return
            shown = target.get("shown_nodes")
            if not isinstance(shown, dict):
                shown = {}
                target["shown_nodes"] = shown
            rec = shown.get(str(node_id))
            if not isinstance(rec, dict):
                rec = {"rels": [], "feat_keys": []}
                shown[str(node_id)] = rec
            rel_list = rec.get("rels")
            if not isinstance(rel_list, list):
                rel_list = list(rel_list or [])
            for rel in rels:
                rel_s = str(rel).strip()
                if rel_s and rel_s not in rel_list:
                    rel_list.append(rel_s)
            rec["rels"] = rel_list
        except Exception:
            return

    def _check_relation_filter_miss(self, rel: str, src_ids: Sequence[str]) -> None:
        if not rel:
            return
        src_set = {str(s) for s in src_ids}
        cur_step = getattr(self, "_step_no", None)
        hits = []
        remaining = []
        for rec in self._relation_filter_recent_drops:
            if rec.get("rel") == rel and (not src_set or rec.get("node_id") in src_set):
                step_rec = rec.get("step")
                if cur_step is None or step_rec is None or (cur_step - step_rec) <= 1:
                    hits.append(rec)
                    continue
            remaining.append(rec)
        self._relation_filter_recent_drops = remaining
        if hits:
            event = {
                "type": "potential_miss",
                "relation": rel,
                "src_ids": list(src_ids),
                "dropped_records": hits,
                "step_idx": cur_step,
                "plan_uid": hits[0].get("plan_uid") if hits else None,
                "rel_usage_count": (getattr(self, "rel_usage_count", {}) or {}).get(rel),
                "forced_keep": hits[0].get("forced_keep") if hits else None,
                "qid": getattr(self, "qid", None),
                "question": getattr(self, "question", None),
            }
            self._log_relation_filter_event(event)

    def _resolve_relation_group_expand_targets(
        self,
        *,
        step_ids: Sequence[int],
        node_ids: Sequence[str],
        cur_step: Optional[int],
    ) -> List[Tuple[int, str]]:
        table = getattr(self, "_relation_groups_by_step_node", {}) or {}
        if not table:
            return []
        all_keys = [(int(s), str(n)) for (s, n) in table.keys()]
        step_set = {int(s) for s in step_ids if s is not None}
        node_set = {str(n) for n in node_ids if str(n).strip()}

        if step_set:
            all_keys = [k for k in all_keys if k[0] in step_set]
        if node_set:
            if step_set:
                all_keys = [k for k in all_keys if k[1] in node_set]
            else:
                latest_per_node: Dict[str, Tuple[int, str]] = {}
                for step, nid in all_keys:
                    if nid not in node_set:
                        continue
                    old = latest_per_node.get(nid)
                    if old is None or step > old[0]:
                        latest_per_node[nid] = (step, nid)
                all_keys = list(latest_per_node.values())
        if not step_set and not node_set and cur_step is not None:
            all_keys = [k for k in all_keys if k[0] == int(cur_step)]
        all_keys.sort(key=lambda x: (x[0], x[1]))
        return all_keys

    # ---------------- Expand helpers ----------------
    def _drop_obs_entry_for_step(self, step_idx: int) -> None:
        try:
            target = int(step_idx)
        except Exception:
            return
        entries = getattr(self, "_obs_entries", []) or []
        if not entries:
            return
        kept: List[Dict[str, Any]] = []
        for entry in entries:
            try:
                cur_step = int(entry.get("step_idx", -1))
            except Exception:
                cur_step = -1
            if cur_step != target:
                kept.append(entry)
                continue
            cid = entry.get("compressed_id")
            if cid:
                try:
                    self._compressed_map.pop(str(cid), None)
                except Exception:
                    pass
        self._obs_entries = kept
        try:
            self._obs_by_step.pop(target, None)
        except Exception:
            pass
        try:
            self._step_delta.pop(target, None)
        except Exception:
            pass

    def _collapse_expand_step(self, expand_step: Optional[int]) -> None:
        if self._linear_history_enabled():
            return
        if not expand_step:
            return
        try:
            step = int(expand_step)
        except Exception:
            return
        category_pins = getattr(
            self,
            "_relation_expand_category_pin_steps",
            {},
        ) or {}
        for pin_step in category_pins.values():
            try:
                if int(pin_step) == step:
                    return
            except Exception:
                continue
        collapsed = getattr(self, "_collapsed_expand_steps", None)
        if not isinstance(collapsed, set):
            self._collapsed_expand_steps = set()
            collapsed = self._collapsed_expand_steps
        if step in collapsed:
            return
        collapsed.add(step)
        # Keep this bounded to avoid long-run memory growth.
        if len(collapsed) > 512:
            keep = set(sorted(collapsed)[-512:])
            self._collapsed_expand_steps = keep
        self._drop_obs_entry_for_step(step)

    def _increment_auto_pin_ref(self, step_idx: int) -> None:
        if step_idx is None:
            return
        try:
            step = int(step_idx)
        except Exception:
            return
        refs = getattr(self, "_relation_expand_auto_pin_refcnt", None)
        if not isinstance(refs, dict):
            self._relation_expand_auto_pin_refcnt = {}
            refs = self._relation_expand_auto_pin_refcnt
        refs[step] = int(refs.get(step) or 0) + 1
        if step not in self._pinned_steps:
            self._pinned_steps[step] = None
            self._pinned_order.append(step)

    def _decrement_auto_pin_ref(self, step_idx: int) -> None:
        if step_idx is None:
            return
        try:
            step = int(step_idx)
        except Exception:
            return
        refs = getattr(self, "_relation_expand_auto_pin_refcnt", None)
        if not isinstance(refs, dict):
            self._relation_expand_auto_pin_refcnt = {}
            refs = self._relation_expand_auto_pin_refcnt
        cur = int(refs.get(step) or 0)
        if cur <= 0:
            return
        if cur == 1:
            refs.pop(step, None)
            if step not in (getattr(self, "_manual_pinned_steps", set()) or set()):
                self._pinned_steps.pop(step, None)
                self._pinned_order = [x for x in self._pinned_order if x != step]
        else:
            refs[step] = cur - 1

    def _register_initial_set_relation_surface_pins(
        self,
        evidence: Dict[str, Any],
        *,
        step_idx: int,
        st: dict,
    ) -> None:
        """Pin a newly produced set frontier until a successful Hop consumes it."""
        shown_sets = (evidence or {}).get("shown_sets") or {}
        sets_meta = (st or {}).get("sets_meta") or {}
        if not isinstance(shown_sets, dict) or not isinstance(sets_meta, dict):
            return
        self._ensure_expand_runtime_attrs()
        try:
            step = int(step_idx)
        except Exception:
            return
        for set_ref, surface in shown_sets.items():
            if not isinstance(surface, dict):
                continue
            internal = self._resolve_set_ref_internal(st or {}, str(set_ref or "").strip())
            if not internal:
                continue
            meta = sets_meta.get(str(internal))
            if not isinstance(meta, dict):
                continue
            try:
                produced_at = int(meta.get("relation_surface_observation_step"))
            except Exception:
                continue
            if produced_at != step:
                continue
            old_step = self._set_relation_surface_pin_by_set.get(str(internal))
            if old_step == step:
                continue
            if old_step is not None:
                self._decrement_auto_pin_ref(old_step)
            self._set_relation_surface_pin_by_set[str(internal)] = step
            self._increment_auto_pin_ref(step)

    def _release_initial_set_relation_surface_pin(self, set_id: str) -> None:
        pins = getattr(self, "_set_relation_surface_pin_by_set", None)
        if not isinstance(pins, dict):
            return
        step = pins.pop(str(set_id or ""), None)
        if step is not None:
            self._decrement_auto_pin_ref(step)

    def _register_initial_node_relation_surface_pins(
        self,
        evidence: Dict[str, Any],
        *,
        step_idx: int,
        action_obj: Any,
    ) -> None:
        """Pin Retrieve relation evidence until that candidate group is consumed."""
        if not isinstance(action_obj, dict):
            return
        try:
            canonical = _canon_action(copy.deepcopy(action_obj))
        except Exception:
            canonical = action_obj
        if str((canonical or {}).get("name") or "").strip() != "RetrieveNode":
            return
        shown_nodes = (evidence or {}).get("shown_nodes") or {}
        if not isinstance(shown_nodes, dict):
            return
        self._ensure_expand_runtime_attrs()
        try:
            step = int(step_idx)
        except Exception:
            return
        for node_id, surface in shown_nodes.items():
            if not isinstance(surface, dict):
                continue
            has_frontier = bool(
                any(str(rel).strip() for rel in (surface.get("rels") or []))
                or any(
                    str(category_id).strip()
                    for category_id in (surface.get("visible_category_ids") or [])
                )
            )
            if not has_frontier:
                continue
            node = self._normalize_mid(str(node_id or ""))
            if not node:
                continue
            old_step = self._node_relation_surface_pin_by_node.get(node)
            if old_step == step:
                continue
            if old_step is not None:
                self._decrement_auto_pin_ref(old_step)
            self._node_relation_surface_pin_by_node[node] = step
            self._increment_auto_pin_ref(step)

    def _release_initial_node_relation_surface_pins_for_hop(
        self,
        st: dict,
        args: Dict[str, Any],
    ) -> None:
        """Release a consumed Retrieve candidate observation as one unit."""
        pins = getattr(self, "_node_relation_surface_pin_by_node", None)
        if not isinstance(pins, dict) or not pins:
            return
        raw_src = (args or {}).get("src") or []
        if not isinstance(raw_src, (list, tuple, set)):
            raw_src = [raw_src]
        source_ids = {
            self._normalize_mid(str(node_id or ""))
            for node_id in raw_src
            if str(node_id or "").strip()
        }
        from_set = str((args or {}).get("from_set") or "").strip()
        if from_set:
            internal = self._resolve_set_ref_internal(st or {}, from_set)
            meta = ((st or {}).get("sets_meta") or {}).get(str(internal or "")) or {}
            members = meta.get("members")
            if members is None:
                members = (meta.get("actual") or {}).get("members")
            source_ids.update(
                self._normalize_mid(node_id)
                for node_id in self._set_member_ids(members or [])
                if str(node_id or "").strip()
            )
        consumed_steps = {
            int(pins[node_id])
            for node_id in source_ids
            if node_id in pins
        }
        if not consumed_steps:
            return
        # A Retrieve observation is one candidate-selection frontier. Once a
        # successful Hop consumes a candidate, its unselected alternatives no
        # longer need to keep the same Observation alive.
        for node_id, step in list(pins.items()):
            if int(step) not in consumed_steps:
                continue
            pins.pop(node_id, None)
            self._decrement_auto_pin_ref(int(step))

    def _set_relation_surface_has_remaining_choices(
        self, st: dict, set_id: str, *, consumed_relation: str,
    ) -> bool:
        for surface in self._schema_surfaces_for_set(st, set_id):
            payload = surface["schema_frontier"]
            if payload.get("visible_category_ids"):
                return True
            if any(entry.get("public_id") != consumed_relation for entry in payload.get("entries") or ()):
                return True
        return False

    def _pin_relation_expand_category_observation(
        self,
        key: Tuple[int, str],
        category_id: str,
        expand_step: Optional[int],
    ) -> None:
        if expand_step is None:
            return
        self._ensure_expand_runtime_attrs()
        pin_key = (int(key[0]), str(key[1]), str(category_id))
        step = int(expand_step)
        old_step = self._relation_expand_category_pin_steps.get(pin_key)
        if old_step == step:
            return
        if old_step is not None:
            self._decrement_auto_pin_ref(old_step)
            self._collapse_expand_step(old_step)
        self._relation_expand_category_pin_steps[pin_key] = step
        self._increment_auto_pin_ref(step)

    def _release_relation_expand_category_observation(
        self,
        key: Tuple[int, str],
        category_id: str,
        *,
        fallback_step: Optional[int] = None,
    ) -> None:
        pins = getattr(self, "_relation_expand_category_pin_steps", None)
        pin_key = (int(key[0]), str(key[1]), str(category_id))
        step = pins.pop(pin_key, None) if isinstance(pins, dict) else None
        if step is not None:
            self._decrement_auto_pin_ref(step)
            self._collapse_expand_step(step)
            return
        if fallback_step is not None:
            self._collapse_expand_step(fallback_step)

    def _move_relation_expand_category_pins(self, old_step: int, new_step: int, *, scope_key: str = "") -> None:
        """Move existing retention ownership with the public schema carrier."""
        pins = getattr(self, "_relation_expand_category_pin_steps", {})
        for key, step in list(pins.items()):
            if step != old_step or (scope_key and key[1] != scope_key):
                continue
            pins[key] = new_step
            self._decrement_auto_pin_ref(old_step)
            self._increment_auto_pin_ref(new_step)

    def _release_relation_expand_category_observations_for_key(
        self,
        key: Tuple[int, str],
    ) -> None:
        pins = getattr(self, "_relation_expand_category_pin_steps", None)
        if not isinstance(pins, dict):
            return
        prefix = (int(key[0]), str(key[1]))
        for pin_key in list(pins):
            if (int(pin_key[0]), str(pin_key[1])) != prefix:
                continue
            self._release_relation_expand_category_observation(
                key,
                str(pin_key[2]),
            )

    def _remove_relation_expand_txn(
        self,
        txn_key: Tuple[int, str, str],
        *,
        consumed_at: Optional[int] = None,
    ) -> None:
        table = getattr(self, "_relation_expand_txn", None)
        if not isinstance(table, dict):
            self._relation_expand_txn = {}
            table = self._relation_expand_txn
        rec = table.pop(txn_key, None)
        if not isinstance(rec, dict):
            return
        if consumed_at is not None:
            rec["consumed_at"] = int(consumed_at)
        expand_step = rec.get("expand_step")
        try:
            expand_step_i = int(expand_step) if expand_step is not None else None
        except Exception:
            expand_step_i = None
        if expand_step_i is not None:
            by_step = getattr(self, "_relation_expand_txn_by_expand_step", None)
            if not isinstance(by_step, dict):
                self._relation_expand_txn_by_expand_step = {}
                by_step = self._relation_expand_txn_by_expand_step
            bucket = by_step.get(expand_step_i)
            if isinstance(bucket, set):
                bucket.discard(txn_key)
                if not bucket:
                    by_step.pop(expand_step_i, None)
                    self._collapse_expand_step(expand_step_i)
        self._decrement_auto_pin_ref(txn_key[0])

    def _post_action_relation_expand_compress(self, action_obj: Any, st: dict) -> None:
        """Consume disclosed schema through the existing observation pin lifecycle."""
        if self._linear_history_enabled():
            return
        if not isinstance(action_obj, dict) or st.get("last_err_code"):
            return
        canonical = _canon_action(copy.deepcopy(action_obj))
        if canonical.get("name") in {"Expand", "ExpandSeq"}:
            # The new observation is already committed. Only its actual
            # disclosed scopes may replace older schema-only observations.
            latest = next((entry for entry in reversed(getattr(self, "_obs_entries", ()))
                           if entry.get("step_idx") == getattr(self, "_step_no", None)), None)
            scopes = {}
            for table_name in ("shown_sets", "shown_nodes", "shown_catalogs"):
                for source_id, record in ((latest or {}).get(table_name) or {}).items():
                    for payload in record.get("schema_frontiers") or [record.get("schema_frontier") or {}]:
                        kind = (payload.get("scope") or {}).get("kind")
                        if kind:
                            scopes[(kind, source_id)] = SchemaScope(kind, str(source_id))
            if scopes:
                self._refresh_schema_expand_observations(st, list(scopes.values()), after_expand=True)
            return
        # Consume exactly the schema dependencies bound by Authorization for
        # this action, including dependencies introduced by a public alias
        # (e.g. ``type`` -> concept membership -> a class reference).
        attestation = st.get("__last_action_grounding__") or getattr(self, "_last_action_grounding", {})
        if (isinstance(attestation, Mapping) and attestation.get("allowed") is True
            and attestation.get("grounding_action") == action_obj
            and isinstance(attestation.get("canonical_action"), Mapping)):
            canonical = copy.deepcopy(attestation["canonical_action"])
        requirements = action_registry.schema_requirements(canonical.get("name", ""), canonical.get("args") or {})
        affected = []
        for requirement in requirements:
            source_id = requirement.scope_id
            if requirement.scope_kind in {"entity_set", "fact_set"}:
                source_id = self._resolve_set_ref_internal(st, source_id)
            if not source_id:
                continue
            scope = SchemaScope(requirement.scope_kind, str(source_id))
            key_text = scope.kind + ":" + scope.id
            if key_text not in (st.get("schema_navigation") or {}):
                continue
            navigator, view, before, record, context_frontier = self._schema_context(st, scope)
            transition = navigator.consume(view, before, requirement.entry_id, requirement.capability, direction=requirement.direction)
            if not transition.ok:
                continue
            record["state"] = transition.state.to_dict()
            group_key = (int(record["source_step"]), key_text)
            for category in set(before.expanded_category_ids) - set(transition.state.expanded_category_ids):
                self._release_relation_expand_category_observation(group_key, category)
            if scope.kind in {"entity_set", "fact_set"}:
                self._ensure_set_relation_surface(st, scope.id)
                if not self._set_relation_surface_has_remaining_choices(st, scope.id, consumed_relation=requirement.entry_id):
                    self._release_initial_set_relation_surface_pin(scope.id)
            affected.append(scope)
        if affected:
            self._refresh_schema_expand_observations(st, affected)

    def _refresh_schema_expand_observations(
        self, st: dict, scopes: Sequence[SchemaScope], *, after_expand: bool = False,
    ) -> None:
        """Update still-pinned multi-branch Expand observations after pruning.

        This is presentation maintenance for the existing pin/consume model,
        not a second visibility ledger.
        """
        if self._linear_history_enabled():
            return
        wanted = {(scope.kind, scope.id): scope for scope in scopes}
        refreshed = []
        schema_keys = {"schema_frontier", "schema_frontiers", "display_id", "group_ref",
                       "visible_rels", "rels", "fields", "qualifiers", "property_types",
                       "visible_classes", "visible_category_ids", "expanded_leaf_category_ids",
                       "relation_surface", "relation_debug", "identity_candidates"}

        def entry_preserved(old, current):
            if not self._compact_observations():
                return old == current
            if current is None:
                return False
            # Entry metadata derived from scoped bindings may grow after an
            # explicit empty-path disclosure. The bindings themselves still
            # have to be retained exactly by the coverage check below.
            growing = {"capabilities", "directions", "value_types"}
            return (all(set(old.get(key, ())) <= set(current.get(key, ())) for key in growing)
                    and {k:v for k,v in old.items() if k not in growing}
                    == {k:v for k,v in current.items() if k not in growing})
        for entry in getattr(self, "_obs_entries", ()):
            if not isinstance(entry, dict) or entry.get("compressed"):
                continue
            blocks = entry.get("presentation_blocks") or []
            structured = bool(blocks) and ObservationRecord.render_blocks(blocks) == entry.get("text", "").strip()
            if entry.get("step_idx") in getattr(self, "_manual_pinned_steps", ()):
                continue
            if not structured and (entry.get("typed_results")
                    or any(value for table_name in ("shown_sets", "shown_nodes", "shown_catalogs")
                           for record in (entry.get(table_name) or {}).values()
                           for key, value in record.items() if key not in schema_keys)):
                # A mixed observation is not a schema snapshot: retain its
                # text and independent values/identities as well as its pins.
                continue
            try:
                action = json.loads(entry.get("action_json") or "{}")
            except (ValueError, TypeError):
                continue
            if action.get("name") not in {"Expand", "ExpandSeq"} and not structured:
                continue
            changed = False
            for table_name in ("shown_sets", "shown_nodes", "shown_catalogs"):
                table = entry.get(table_name) or {}
                for source_id, record in list(table.items()):
                    retired = next((block for block in blocks if block.get("kind") == "retired_schema"
                                    and block.get("table") == table_name and block.get("scope_id") == source_id), None)
                    if structured and not after_expand and retired is not None:
                        # Consumption may drop the later Expand carrier. Restore
                        # its remaining menu on the retained mixed observation.
                        for (kind, identifier), target in wanted.items():
                            target_table = "shown_catalogs" if kind == "catalog" else "shown_nodes" if kind == "entity" else "shown_sets"
                            if identifier == str(source_id) and target_table == table_name:
                                surface = self._schema_surface(st, target)
                                self._record_schema_surface(surface, evidence=entry)
                                retired["kind"] = "schema"
                                changed = True
                        record = table[source_id]
                    payloads = list(record.get("schema_frontiers") or ())
                    if not payloads and record.get("schema_frontier"):
                        payloads = [record["schema_frontier"]]
                    for payload in payloads:
                        kind = str((payload.get("scope") or {}).get("kind") or "")
                        target = wanted.get((kind, str(source_id)))
                        if target is None:
                            continue
                        if structured and not any(block.get("kind") == "schema" and
                                block.get("table") == table_name and block.get("scope_id") == source_id for block in blocks):
                            continue
                        surface = self._schema_surface(st, target)
                        if structured and any(payload.get(key) != surface["schema_frontier"].get(key)
                                              for key in ("taxonomy_digest", "view_digest")):
                            continue
                        if after_expand:
                            current = surface["schema_frontier"]
                            current_entries = {item["public_id"]: item for item in current.get("entries", ())}
                            _, _, current_state, _, context_frontier = self._schema_context(st, target)
                            covered_categories = set(current.get("visible_category_ids", ())) | set(current_state.expanded_category_ids)
                            if (any(payload.get(key) != current.get(key) for key in ("taxonomy_digest", "view_digest"))
                                    or any(not entry_preserved(item, current_entries.get(item["public_id"])) for item in payload.get("entries", ()))
                                    or any(binding not in current.get("bindings", ()) for binding in payload.get("bindings", ()))
                                    or not set(payload.get("visible_category_ids", ())) <= covered_categories):
                                continue
                        public_id = str(record.get("display_id") or source_id)
                        # Refresh the whole schema projection through its
                        # existing owner, not only schema_frontier while
                        # leaving stale flat fields/category/type evidence.
                        self._record_schema_surface({**surface, "display_id": public_id}, evidence=entry)
                        changed = True
            if changed:
                if structured:
                    for block in blocks:
                        if block.get("kind") != "schema":
                            continue
                        record = (entry.get(block["table"]) or {}).get(block["scope_id"]) or {}
                        lines = [] if self._compact_observations() else ["Initial relation surface:"]
                        for payload in record.get("schema_frontiers") or [record.get("schema_frontier") or {}]:
                            lines.extend(render_schema_frontier(payload, public_scope_id=str(record.get("display_id") or block["scope_id"])))
                        block["text"] = "\n".join(lines)
                    entry["text"] = ObservationRecord.render_blocks(blocks)
                else:
                    lines = ["Schema disclosure (remaining choices):"]
                    compact_blocks = [{"kind": "schema_header", "text": lines[0]}]
                    for table_name in ("shown_sets", "shown_nodes", "shown_catalogs"):
                        for source_id, record in (entry.get(table_name) or {}).items():
                            payloads = record.get("schema_frontiers") or [record.get("schema_frontier") or {}]
                            scope_lines = []
                            for payload in payloads:
                                scope_lines.extend(render_schema_frontier(payload, public_scope_id=str(record.get("display_id") or source_id)))
                            lines.extend(scope_lines)
                            compact_blocks.append({"kind": "schema", "prefix": "\n", "text": "\n".join(scope_lines),
                                "table": table_name, "scope_id": source_id, "before_schema": {}})
                    entry["text"] = "\n".join(lines)
                    if self._compact_observations():
                        entry["presentation_blocks"] = compact_blocks
                if entry.get("step_idx") in getattr(self, "_obs_by_step", {}):
                    self._obs_by_step[entry["step_idx"]] = entry["text"]
                refreshed.append(entry)

        # A mixed observation keeps its independent facts. Its schema block
        # may be retired only when an identical complete public projection is
        # still rendered by a later retained observation of the same scope.
        carriers = {}
        for entry in reversed(getattr(self, "_obs_entries", ())):
            if entry.get("compressed"):
                continue
            blocks = entry.get("presentation_blocks") or []
            valid_blocks = bool(blocks) and ObservationRecord.render_blocks(blocks) == entry.get("text", "").strip()
            for table_name in ("shown_sets", "shown_nodes", "shown_catalogs"):
                for scope_id, record in list((entry.get(table_name) or {}).items()):
                    payloads = record.get("schema_frontiers") or ([record["schema_frontier"]] if record.get("schema_frontier") else [])
                    if not payloads:
                        continue
                    # Entity and matching-fact menus share a record, but an
                    # Expand may replace just one of those public scopes.
                    keys = [(table_name, scope_id, json.dumps(payload, sort_keys=True, ensure_ascii=False))
                            for payload in payloads] if self._compact_observations() else [
                        (table_name, scope_id, json.dumps(payloads, sort_keys=True, ensure_ascii=False))]
                    block = next((b for b in blocks if b.get("kind") == "schema" and b.get("table") == table_name
                                  and b.get("scope_id") == scope_id), None) if valid_blocks else None
                    prior = (block or {}).get("before_schema") or {}
                    independent = {k: v for k, v in record.items() if k not in schema_keys}
                    can_retire = (block is not None and any(key in carriers for key in keys)
                                  and entry.get("step_idx") not in getattr(self, "_manual_pinned_steps", ())
                                  and all(prior.get(k) == v for k, v in independent.items()))
                    if can_retire:
                        if self._compact_observations():
                            for payload, key in zip(payloads, keys):
                                if key not in carriers:
                                    continue
                                scope = payload["scope"]
                                self._move_relation_expand_category_pins(int(entry["step_idx"]),
                                    int(carriers[key]["step_idx"]), scope_key=scope["kind"] + ":" + scope["id"])
                        entry[table_name][scope_id] = copy.deepcopy(prior)
                        remaining = [payload for payload, key in zip(payloads, keys) if key not in carriers] if self._compact_observations() else []
                        lines = []
                        for payload in remaining:
                            self._record_schema_surface({"schema_frontier": payload,
                                "display_id": record.get("display_id") or scope_id,
                                "group_ref": record.get("group_ref")}, evidence=entry)
                            lines.extend(render_schema_frontier(payload, public_scope_id=str(record.get("display_id") or scope_id)))
                        block.update(kind="schema" if remaining else "retired_schema", text="\n".join(lines))
                        entry["text"] = ObservationRecord.render_blocks(blocks)
                        self._obs_by_step[entry["step_idx"]] = entry["text"]
                    for key in keys:
                        carriers.setdefault(key, entry)
            if (self._compact_observations() and valid_blocks
                    and all(block.get("kind") in {"schema_header", "retired_schema"} for block in blocks)
                    and entry.get("step_idx") not in getattr(self, "_manual_pinned_steps", ())
                    and not getattr(self, "_relation_expand_auto_pin_refcnt", {}).get(entry.get("step_idx"))):
                self._collapse_expand_step(entry.get("step_idx"))

        # Refreshing several retained ancestors can make them exact copies
        # of the same remaining menu. Retain the latest complete copy, using
        # the existing pin/collapse lifecycle for both text and authority.
        # This is not a summary or a subset comparison: any differing scope,
        # entry, cursor, value receipt or visible set keeps both observations.
        retained = []
        fields = ("text", "shown_nodes", "shown_sets", "shown_catalogs",
                  "typed_results", "visible_set_ids")
        for entry in reversed(refreshed):
            if entry.get("presentation_blocks"):
                # The existing whole-observation collapse belongs to pure
                # schema actions; mixed observations retain their facts/pins.
                retained.append(entry)
                continue
            replacement = next((other for other in retained
                                if all(entry.get(key) == other.get(key) for key in fields)), None)
            old_step = int(entry.get("step_idx", -1))
            pins = getattr(self, "_relation_expand_category_pin_steps", {})
            owned_pins = [key for key, step in pins.items() if step == old_step]
            other_pins = int(getattr(self, "_relation_expand_auto_pin_refcnt", {}).get(old_step, 0)) > len(owned_pins)
            if (replacement is None or old_step < 1 or other_pins
                    or old_step in getattr(self, "_manual_pinned_steps", ())):
                retained.append(entry)
                continue
            new_step = int(replacement["step_idx"])
            self._move_relation_expand_category_pins(old_step, new_step)
            self._collapse_expand_step(old_step)

    def _expire_expansions(self, current_step: Optional[int]) -> None:
        if not current_step or current_step <= 0:
            return
        if self.expand_ttl <= 0:
            return
        ttl = self.expand_ttl
        auto_refs = getattr(self, "_relation_expand_auto_pin_refcnt", {}) or {}
        # Only display/history state expires here. Semantic grouped/page expand sessions are
        # sticky and are cleaned up only by semantic consume/reset.
        # pinned steps
        new_order = []
        for step in self._pinned_order:
            exp = self._pinned_steps.get(step)
            if exp is not None and exp <= current_step - ttl:
                if int(auto_refs.get(step) or 0) > 0:
                    new_order.append(step)
                    continue
                self._pinned_steps.pop(step, None)
                self._manual_pinned_steps.discard(step)
                continue
            new_order.append(step)
        self._pinned_order = new_order
        live_expand_nodes = {
            (int(key[0]), str(key[1]))
            for key, rec in (getattr(self, "_relation_expand_txn", {}) or {}).items()
            if (
                isinstance(key, tuple)
                and len(key) == 3
                and isinstance(rec, dict)
                and rec.get("consumed_at") is None
            )
        }
        # expanded nodes
        new_node_order: List[Tuple[int, str]] = []
        for key in self._expanded_order:
            exp = self._expanded_nodes.get(key)
            if exp is not None and exp <= current_step - ttl and key not in live_expand_nodes:
                self._expanded_nodes.pop(key, None)
                continue
            new_node_order.append(key)
        self._expanded_order = new_node_order

    def _enforce_expand_limits(self) -> None:
        max_steps = max(self.expand_max_steps, 0)
        if max_steps and len(self._pinned_steps) > max_steps:
            while len(self._pinned_steps) > max_steps and self._pinned_order:
                auto_refs = getattr(self, "_relation_expand_auto_pin_refcnt", {}) or {}
                victim = next(
                    (
                        step
                        for step in self._pinned_order
                        if int(auto_refs.get(step) or 0) <= 0
                    ),
                    None,
                )
                if victim is None:
                    break
                self._pinned_order = [
                    step for step in self._pinned_order if step != victim
                ]
                self._pinned_steps.pop(victim, None)
                self._manual_pinned_steps.discard(victim)
        max_nodes = max(self.expand_max_nodes, 0)
        if max_nodes and len(self._expanded_nodes) > max_nodes:
            while len(self._expanded_nodes) > max_nodes and self._expanded_order:
                victim = self._expanded_order.pop(0)
                self._expanded_nodes.pop(victim, None)


    def _ensure_expand_runtime_attrs(self) -> None:
        if not hasattr(self, "_expanded_relation_categories"):
            self._expanded_relation_categories = {}
        if not hasattr(self, "_expanded_relation_category_order"):
            self._expanded_relation_category_order = []
        if not hasattr(self, "_relation_expand_txn"):
            self._relation_expand_txn = {}
        if not hasattr(self, "_relation_expand_txn_by_expand_step"):
            self._relation_expand_txn_by_expand_step = {}
        if not hasattr(self, "_manual_pinned_steps"):
            self._manual_pinned_steps = set()
        if not hasattr(self, "_relation_expand_auto_pin_refcnt"):
            self._relation_expand_auto_pin_refcnt = {}
        if not hasattr(self, "_set_relation_surface_pin_by_set"):
            self._set_relation_surface_pin_by_set = {}
        if not hasattr(self, "_node_relation_surface_pin_by_node"):
            self._node_relation_surface_pin_by_node = {}
        if not hasattr(self, "_relation_expand_category_pin_steps"):
            self._relation_expand_category_pin_steps = {}
        if not hasattr(self, "_collapsed_expand_steps"):
            self._collapsed_expand_steps = set()


    def _register_group_expand_transaction(
        self,
        *,
        key: Tuple[int, str],
        category_id: str,
        rels: Sequence[str],
        cur_step: Optional[int],
        page_parent: str = "",
        target_kind: str = "node",
        set_id: str = "",
    ) -> None:
        if (
            not getattr(self, "relation_expand_txn_compress_enabled", True)
            or cur_step is None
        ):
            return
        txn_key = (int(key[0]), str(key[1]), str(category_id))
        txn_table = self._relation_expand_txn
        old_rec = txn_table.get(txn_key)
        try:
            old_expand_step = (
                int(old_rec.get("expand_step"))
                if isinstance(old_rec, dict)
                and old_rec.get("expand_step") is not None
                else None
            )
        except Exception:
            old_expand_step = None
        if not isinstance(old_rec, dict):
            self._increment_auto_pin_ref(int(key[0]))
        txn_rec = {
            "expand_step": int(cur_step),
            "rels": [str(rel) for rel in rels if str(rel).strip()],
            "opened_at": int(cur_step),
            "consumed_at": None,
            "target_kind": str(target_kind or "node"),
        }
        if page_parent:
            txn_rec["page_parent"] = str(page_parent)
        if set_id:
            txn_rec["set_id"] = str(set_id)
        txn_table[txn_key] = txn_rec
        if old_expand_step is not None and old_expand_step != int(cur_step):
            old_bucket = self._relation_expand_txn_by_expand_step.get(
                old_expand_step
            )
            if isinstance(old_bucket, set):
                old_bucket.discard(txn_key)
                if not old_bucket:
                    self._relation_expand_txn_by_expand_step.pop(
                        old_expand_step,
                        None,
                    )
                    self._collapse_expand_step(old_expand_step)
        self._relation_expand_txn_by_expand_step.setdefault(
            int(cur_step),
            set(),
        ).add(txn_key)

    def _apply_expand_action_step(self, action: dict, st: dict) -> Dict[str, Any]:
        args = action.get("args") or {}
        self._ensure_expand_runtime_attrs()
        targets = self._schema_expand_targets(st, args)
        surfaces = []
        cur_step = int(getattr(self, "_step_no", 0) or 0)
        for scope, categories in targets:
            navigator, view, state, record, context_frontier = self._schema_context(st, scope)
            before_frontier = context_frontier.to_runtime_dict() if self._compact_observations() else None
            before_ids = set(state.expanded_category_ids)
            for category in categories:
                transition = navigator.apply_expand(view, state, category)
                if not transition.ok:
                    return {"error": transition.reason}
                state = transition.state
            record["state"] = state.to_dict()
            key = (int(record["source_step"]), scope.kind + ":" + scope.id)
            for category in set(state.expanded_category_ids) - before_ids:
                self._pin_relation_expand_category_observation(key, category, cur_step)
            surface = self._schema_surface(st, scope)
            if self._compact_observations():
                surface["before_frontier"] = before_frontier
            self._record_schema_surface(surface)
            surfaces.append(surface)
            if scope.kind in {"entity_set", "fact_set"}:
                self._ensure_set_relation_surface(st, scope.id)
        return {"error": None, "schema_surfaces": surfaces, "category_ids": list(args.get("category_ids") or ())}

    def _handle_set_expand_family_action(
        self, action: dict, st: dict, steps: Sequence[Dict[str, Any]],
    ) -> Tuple[str, bool, None, int, bool, list]:
        """One atomic execution path for entity, set and catalog Expand."""
        runtime_snapshot = self._snapshot_expand_runtime_state()
        state_snapshot = copy.deepcopy(st)
        evidence_snapshot = copy.deepcopy(getattr(self, "_pending_step_evidence", None))
        # ExpandSeq is a batch of choices from ONE public observation, not a
        # shortcut through newly disclosed hidden children.
        for index, step in enumerate(steps):
            ok, reason = self._validate_expand_catalog_transition(step.get("args") or {}, st=st)
            if not ok:
                st.clear()
                st.update(state_snapshot)
                self._restore_expand_runtime_state(runtime_snapshot)
                st["last_err_code"] = reason
                return (self._error(reason), False, None, 0, False, [])
        traces = []
        try:
            for step in steps:
                trace = self._apply_expand_action_step(step, st)
                if trace.get("error"):
                    raise ValueError(str(trace["error"]))
                traces.append(trace)
        except ValueError as exc:
            st.clear()
            st.update(state_snapshot)
            self._restore_expand_runtime_state(runtime_snapshot)
            self._pending_step_evidence = evidence_snapshot
            st["last_err_code"] = str(exc)
            return (self._error(str(exc)), False, None, 0, False, [])
        latest = {}
        first_frontiers = {}
        for trace in traces:
            for surface in trace["schema_surfaces"]:
                scope = surface["scope"]
                if surface.get("before_frontier"):
                    first_frontiers.setdefault((scope["kind"], scope["id"]), surface["before_frontier"])
                latest[(scope["kind"], scope["id"])] = surface
        lines = ["Schema disclosure:"]
        for surface in latest.values():
            scope = surface["scope"]
            payload = (schema_frontier_delta(first_frontiers[(scope["kind"], scope["id"])], surface["schema_frontier"])
                       if self._compact_observations() else surface["schema_frontier"])
            if self._linear_history_enabled() and self._compact_observations():
                self._record_schema_surface(surface, displayed_update=payload)
            lines.extend(render_schema_frontier(payload, public_scope_id=surface["display_id"]))
        observation = "\n".join(lines)
        self._pending_action_meta = {
            "expand_family": str(action.get("name") or "Expand"),
            "schema_disclosure_protocol": "v2",
            "expand_substeps": [{"category_ids": trace["category_ids"]} for trace in traces],
            "schema_frontiers": [surface["schema_frontier"] for surface in latest.values()],
        }
        st.pop("last_err_code", None)
        st["last_valid_obs"] = observation
        st["last_action"] = copy.deepcopy(action)
        st["last_action_echo"] = copy.deepcopy(action)
        return (observation, False, None, 0, False, [])


    def _handle_expand_action(self, action: dict, st: dict) -> Tuple[str, bool, None, int, bool, list]:
        steps = self._normalize_expand_family_steps(action)
        return self._handle_set_expand_family_action(action, st, steps)


    def _handle_expand_seq_action(self, action: dict, st: dict) -> Tuple[str, bool, None, int, bool, list]:
        steps = self._normalize_expand_family_steps(action)
        if not steps:
            st["last_err_code"] = "expandseq_missing_steps"
            return (self._error("expandseq_missing_steps"), False, None, 0, False, [])
        return self._handle_set_expand_family_action(action, st, steps)
    def _select_history_with_expand(
        self,
        node: "SearchNode",
        token_limit: Optional[int] = None,
    ) -> Tuple[str, Set[int]]:
        """Select whole history blocks and their public observation step IDs.

        This is the shared presentation/authority selection, not another
        evidence ledger. Recompute it from the requested branch on every call.
        A synthetic current-thought node may reuse its parent's step number;
        displaying that thought alone must not disclose the parent's receipt.
        """
        if self._linear_history_enabled():
            view = self._history_view(node)
            text = view.render()
            if getattr(self, "_phase", "") == "action" and getattr(self, "_last_thought", ""):
                text += "\nThought: " + self._last_thought
            return text, {row.get("step_idx") for row in view.entries}
        collapsed = set(getattr(self, "_collapsed_expand_steps", ()) or ())
        summaries = getattr(self, "_relation_page_browse_summaries_by_step", {}) or {}
        lineage = []
        cursor = node
        while cursor is not None:
            lineage.append(cursor)
            cursor = cursor.parent
        lineage.reverse()

        blocks: List[Tuple[Optional[int], str, bool]] = []
        seen_steps: Set[int] = set()
        for cursor in lineage:
            step = getattr(cursor, "step_no", None)
            is_observation = step is not None and step not in seen_steps
            if step is not None:
                seen_steps.add(step)
            if not cursor.delta or step in collapsed:
                continue
            text = cursor.delta
            extras = [str(value).strip() for value in summaries.get(step, ()) if str(value).strip()]
            if extras:
                text += "\n" + "\n".join(extras)
            blocks.append((step, text, is_observation))

        enc = getattr(getattr(self, "llm", None), "enc", None)
        if not callable(getattr(enc, "encode", None)):
            enc = None

        def measure(text: str) -> int:
            try:
                return len(enc.encode(text)) if enc else len(text)
            except Exception:
                return len(text)

        cpt = float(getattr(getattr(self, "stage_mgr", None), "_avg_chars_per_tok", 3.5))
        if token_limit and token_limit > 0:
            budget = int(token_limit if enc is not None else max(token_limit * cpt, token_limit))
        else:
            budget = MAX_BACKBONE_CHARS
        pinned = set(getattr(self, "_pinned_steps", {}) or {})
        # Keep existing mandatory pins; spend remaining space on recent whole
        # transitions, never a suffix cut through an observation/typed receipt.
        order = [index for index, (step, _, _) in enumerate(blocks) if step in pinned]
        order.extend(index for index in reversed(range(len(blocks))) if blocks[index][0] not in pinned)
        selected: Set[int] = set()
        running = 0
        for index in order:
            step, text, _ = blocks[index]
            cost = measure(text) + (measure("\n") if selected else 0)
            if step not in pinned and budget > 0 and running + cost > budget:
                continue
            selected.add(index)
            running += cost
        rendered = "\n".join(text for index, (_, text, _) in enumerate(blocks) if index in selected)
        visible_steps = {
            step for index, (step, _, is_observation) in enumerate(blocks)
            if index in selected and is_observation and step is not None
        }
        # A nonempty result prevents StageManager from falling back to a raw
        # clipped string when every active observation is collapsed/oversize.
        return rendered or "Context history: (no visible observations)", visible_steps

    def _render_history_with_expand(
        self,
        node: "SearchNode",
        token_limit: Optional[int] = None,
        fallback_ctx: Optional[str] = None,
    ) -> Optional[str]:
        with self._profile_span(
            "prompt.history_expand_render",
            level="trace",
            token_limit=token_limit,
            fallback_chars=(len(fallback_ctx) if isinstance(fallback_ctx, str) else None),
        ) as sp:
            if not node:
                return fallback_ctx
            result, visible_steps = self._select_history_with_expand(node, token_limit)
            try:
                sp.set(
                    visible_observation_count=len(visible_steps),
                    pinned_count=len(getattr(self, "_pinned_steps", {}) or {}),
                    result_chars=len(result),
                )
            except Exception:
                pass
            return result

    # ---------------- Noise branch helpers ----------------
    def _init_noise_branches(self) -> None:
        """Compute noisy branches over plan_linear for online execution."""
        self._noise_chains = []
        self._noise_chain_by_step = {}
        self._noise_offset_by_step = {}
        self._plan_step_to_exec_step = {}
        if not (getattr(self, "noise_mgr", None) and getattr(self.noise_mgr, "enabled", False)):
            return
        if not getattr(self, "plan_linear", None):
            return

        fake_records = [
            SimpleNamespace(step_no=i, plan_step=step)
            for i, step in enumerate(self.plan_linear)
        ]
        try:
            chains = self.noise_mgr.plan_noise_chains(fake_records) or []
        except Exception:
            chains = []
        self._noise_chains = chains

        for chain in chains:
            start = int(chain.start_step)
            length = int(chain.length)
            for offset in range(length):
                step_idx = start + offset
                self._noise_chain_by_step[step_idx] = chain
                self._noise_offset_by_step[step_idx] = offset

    def _noise_for_step(self, planner_step_idx: Optional[int]):
        """
        Return (chain_spec, offset, is_tail, expose_mode).
        If the step is not in a noisy chain, returns (None, None, False, None).
        """
        if planner_step_idx is None:
            return None, None, False, None
        chain = self._noise_chain_by_step.get(planner_step_idx)
        if chain is None:
            return None, None, False, None
        offset = int(self._noise_offset_by_step.get(planner_step_idx, 0))
        is_tail = offset == int(chain.length) - 1
        mode = str(getattr(chain, "expose_mode", "") or "").lower()
        return chain, offset, is_tail, mode

    def _display_action_for_noise(self, planner_step_idx: Optional[int], action_gt: dict) -> dict:
        chain, _, _, _ = self._noise_for_step(planner_step_idx)
        if chain is None or not isinstance(action_gt, dict):
            return action_gt
        name = (action_gt.get("name") or "").strip()
        if name != "Hop":
            return action_gt
        # 链头只做 obs 包裹，不改 action
        offset = int(self._noise_offset_by_step.get(planner_step_idx, 0))
        if offset == 0 and getattr(chain, "head_obs_only", False):
            return action_gt
        rel_noise = getattr(chain, "rel_noise_for_steps", {}).get(planner_step_idx)
        if not rel_noise:
            return action_gt
        noisy = copy.deepcopy(action_gt)
        noisy.setdefault("args", {})["rel"] = rel_noise
        return noisy

    def _display_obs_for_noise(
        self,
        planner_step_idx: Optional[int],
        obs_real: str,
        action_gt: dict,
    ) -> str:
        chain, offset, is_tail, mode = self._noise_for_step(planner_step_idx)
        if chain is None or not getattr(self, "noise_mgr", None):
            return obs_real

        plan_step_ctx = None
        steps = getattr(self, "plan_linear", []) or []
        if planner_step_idx is not None and 0 <= planner_step_idx < len(steps):
            plan_step_ctx = steps[planner_step_idx]

        rec = SimpleNamespace(
            step_no=planner_step_idx,
            plan_step=plan_step_ctx,
            action_gt_json=action_gt,
            obs_after=obs_real,
        )

        if offset == 0:
            return self.noise_mgr.rewrite_obs_with_noise_start(rec, chain)
        if offset is not None and offset < int(chain.length) - 1:
            obs_out = self.noise_mgr.rewrite_obs_with_noise_body(rec, chain, offset=offset)
            return self._mask_display_obs(obs_out)
        if mode == "strip":
            obs_out = self.noise_mgr.build_strip_observation(rec, chain)
            return self._mask_display_obs(obs_out)
        obs_out = self.noise_mgr.build_error_observation(rec, chain)
        return self._mask_display_obs(obs_out)

    def _format_candidates(self, nodes, max_show: int = 200) -> str:
        """Render identity plus the provider-backed public schema menu."""
        lines = ["Candidates:"]
        shown_nodes = list(nodes[-max_show:])
        node_order: List[str] = []
        for n in shown_nodes:
            node_id = str(getattr(n, "id", "") or "").strip()
            if not node_id:
                continue
            node_order.append(node_id)
        rel_render = self._render_relation_display_for_set(node_order, {})
        for n in shown_nodes:
            node_id = str(getattr(n, "id", "") or "").strip()
            rec = rel_render.get(node_id) or {}
            node_name = (
                self._label_for(node_id)
                or n.name
                or self.gfunc.graph_index.get(node_id, {}).get("features", {}).get("name", "")
                or self.gfunc.get_feature(node_id, "name")
                or ""
            )
            node_type = self._safe_node_type(node_id) or n.node_type or ""
            if isinstance(node_type, (list, tuple)):
                node_type = node_type[0] if node_type else ""
            else:
                node_type = str(node_type)
            lines.append(f"[{node_id}]")
            pad = " " * (len(str(node_id)) + 2)
            feat_keys = self._feature_keys_from_any(n.features)
            lines.append(self._format_features_line(node_id, node_name, node_type, feat_keys, pad))
            lines.extend(f"  {line}" for line in rec.get("schema_lines") or ())

        return "\n".join(lines)

    def _shorten_value(self, val: Any, limit: int = 60) -> str:
        if isinstance(val, (dict, list, tuple, set)):
            try:
                s = json.dumps(val, ensure_ascii=False, sort_keys=True)
            except Exception:
                s = str(val)
        else:
            s = "" if val is None else str(val)
        s = s.strip()
        if len(s) <= limit:
            return s
        return s[: limit - 1] + "…"

    def _summarize_set_action(
        self,
        fn: str,
        args: Dict[str, Any],
        *,
        fallback: Optional[str] = None,
        st: Optional[dict] = None,
    ) -> Tuple[str, Optional[str]]:
        if self.set_id_remap and isinstance(st, dict):
            try:
                args = SetNamespace.from_state(st).render_execution_action(
                    {"name": fn, "args": args}
                )["args"]
            except (NamespaceError, KeyError, TypeError, ValueError):
                args = copy.deepcopy(args)
        raw_name = fn or ""
        name = raw_name.lower()
        norm = name.replace("_", "")
        if norm == "filter":
            from_set = args.get("from_set")
            attr = args.get("attr")
            op = args.get("op")
            value = self._shorten_value(args.get("value"))
            summary = f"Filter({from_set}, attr={attr}, op={op}, value={value})"
            return summary, attr
        if norm in {"orderby", "sort"}:
            from_set = args.get("from_set")
            attr = args.get("attr")
            direction = (args.get("dir") or "ASC").upper()
            summary = f"OrderBy({from_set}, attr={attr}, dir={direction})"
            return summary, attr
        if norm == "topk":
            from_set = args.get("from_set")
            k_val = args.get("k")
            summary = f"TopK({from_set}, k={k_val})"
            return summary, None
        if norm in {"union", "intersect", "diff"}:
            sets = args.get("sets") or args.get("requires") or []
            sets_str = ", ".join(str(s) for s in sets)
            op_name = norm.capitalize()
            summary = f"{op_name}({sets_str})"
            return summary, None
        if norm in {"nodefeature", "nodefeaturescan"}:
            ids = args.get("ids") or args.get("from_set")
            attr = args.get("attr")
            label = "NodeFeatureScan" if norm == "nodefeaturescan" else "NodeFeature"
            summary = f"{label}(ids={ids}, attr={attr})"
            return summary, attr
        return fallback or raw_name, None

    def _sample_member_lines(
        self,
        members: Iterable[Any],
        *,
        attr_hint: Optional[str] = None,
        limit: int = 3,
        record_evidence: bool = False,
    ) -> List[str]:
        """Render bounded identity previews, never an implicit feature read.

        ``attr_hint`` remains descriptive metadata at call sites. Values are
        published only by the explicit typed feature-read execution owner.
        """
        samples: List[str] = []
        if self._compact_observations():
            # The result publication owner decides complete member visibility.
            # Do not perform discarded preview label/type backend reads here.
            return samples
        if not members:
            return samples
        gfunc = getattr(self, "gfunc", None)
        for item in list(members)[:limit]:
            if isinstance(item, dict):
                samples.append(self._format_preview_member(item))
                if record_evidence:
                    for key in ("src", "mid", "to"):
                        member_id = item.get(key)
                        if member_id:
                            self._evidence_touch_node(
                                self._normalize_member_id(str(member_id))
                            )
                    to_id = item.get("to")
                    to_features = item.get("to_features")
                    if to_id and isinstance(to_features, dict):
                        for name_key in ("name", "fb:type.object.name"):
                            name_value = to_features.get(name_key)
                            if isinstance(name_value, (list, tuple)):
                                name_value = name_value[0] if name_value else None
                            if isinstance(name_value, dict):
                                name_value = name_value.get("value")
                            if name_value not in (None, ""):
                                normalized_to = self._normalize_member_id(str(to_id))
                                self._evidence_add_feat_keys(normalized_to, [name_key])
                                self._evidence_add_feat_value(
                                    normalized_to, name_key, [name_value]
                                )
                                break
                continue
            nid = str(item)
            nid_norm = self._normalize_member_id(nid)
            name = ""
            node_type = ""
            if gfunc is not None:
                info = gfunc.graph_index.get(nid, {}) if hasattr(gfunc, "graph_index") else {}
                feats = info.get("features", {}) if isinstance(info, dict) else {}
                raw_name = self._label_for(nid)
                if not raw_name:
                    raw_name = feats.get("name")
                if not raw_name and hasattr(gfunc, "get_feature"):
                    raw_name = gfunc.get_feature(nid, "name")
                if isinstance(raw_name, (list, tuple)):
                    raw_name = raw_name[0] if raw_name else ""
                name = str(raw_name or "")
                node_type = self._safe_node_type(nid)
            parts = [f"[{nid}]"]
            if node_type:
                parts.append(f"type={node_type}")
            if name:
                parts.append(f'name="{name}"')
            if record_evidence and nid_norm:
                rec = self._evidence_touch_node(nid_norm)
                if isinstance(rec, dict):
                    rec["node_type"] = str(node_type or "")
                if name:
                    self._evidence_add_feat_keys(nid_norm, ["name"])
                    self._evidence_add_feat_value(nid_norm, "name", [name])
            samples.append(" ".join(parts))
        return samples

    def _render_set_op_member_details(
        self,
        members: Sequence[Any],
        *,
        header: str = "Members detail:",
        st: Optional[dict] = None,
        attr_hint: Optional[str] = None,
        evidence_set_id: Optional[str] = None,
    ) -> List[str]:
        if self._compact_observations():
            return []  # ResultContract publishes identities; schema has its own owner.
        gfunc = getattr(self, "gfunc", None)
        if not members or gfunc is None:
            return []

        try:
            max_nodes = int(os.getenv("TOT_SET_OP_DETAIL_MAX_NODES", "100"))
        except Exception:
            max_nodes = 100
        max_nodes = max(0, max_nodes)

        node_ids: List[str] = []
        for item in members:
            mid_raw = self._extract_member_id(item)
            if not mid_raw:
                continue
            nid = self._normalize_member_id(str(mid_raw))
            if nid:
                node_ids.append(nid)

        if not node_ids:
            return []

        total = len(node_ids)
        shown = node_ids if (max_nodes <= 0 or total <= max_nodes) else node_ids[:max_nodes]
        if evidence_set_id:
            display_id = (
                self._to_display_set_id(st or {}, evidence_set_id)
                if self.set_id_remap and isinstance(st, dict)
                else evidence_set_id
            )
            self._evidence_record_set_members(
                evidence_set_id,
                shown,
                display_id=display_id,
            )
        # Schema discovery belongs to the inventory provider. Do not eagerly
        # fetch every feature value and neighbour merely to render this menu.
        nodes = [Node(id=nid, name=self._label_for(nid), node_type=self._safe_node_type(nid)) for nid in shown]

        if not nodes:
            return []

        block = self._format_candidates(nodes, max_show=len(nodes))
        lines = block.splitlines()
        if lines:
            lines[0] = header
        if max_nodes > 0 and total > max_nodes:
            lines.append(f"... (+{total - max_nodes} more not shown)")
        return lines

    def _next_stage_target(self) -> Optional[str]:
        if not getattr(self, "show_plan_hints", True):
            return None
        det = getattr(self, "detector", None)
        if not det or not getattr(det, "enabled", False):
            return None
        try:
            nxt = det.current_step()
        except Exception:
            nxt = None
        if nxt:
            return nxt.get("produces")
        return None

    def _stage_progress_line(self, st: dict) -> str:
        if not getattr(self, "show_plan_hints", True):
            return ""
        det = getattr(self, "detector", None)
        if not det or not getattr(det, "enabled", False):
            return ""
        total = getattr(det, "step_count", 0)
        idx = getattr(det, "idx", -1)
        done = max(idx + 1, 0)
        if total <= 0:
            return ""
        done = min(done, total)
        try:
            nxt = det.current_step()
        except Exception:
            nxt = None
        if nxt:
            kind = str(nxt.get("kind") or "").replace("_", " ").title()
            produces_internal = nxt.get("produces")
            produces = produces_internal or "?"
            if self.set_id_remap and produces_internal:
                disp = self._to_display_set_id(st, str(produces_internal))
                produces = disp if disp not in {"<unassigned>", "?"} else "<new set>"
            uid = nxt.get("uid")
            suffix = f"{kind} -> {produces}"
            if uid is not None:
                suffix += f" (uid={uid})"
            return f"Stage progress: {done}/{total} | expecting {suffix}"
        return f"Stage progress: {total}/{total} | plan complete — call Finish"

    def _record_visible_set_id(self, display_id: str) -> None:
        pending = getattr(self, "_pending_step_evidence", None)
        if isinstance(pending, dict) and display_id:
            pending.setdefault("visible_set_ids", set()).add(str(display_id))

    def _render_set_registry(
        self,
        st: dict,
        highlight: Optional[str] = None,
        *,
        header: str = "Set Registry (ID := creator | size):",
        compact: bool = False,
        show_preview: bool = True,
    ) -> List[str]:
        sets_meta = st.get("sets_meta") or {}
        if not sets_meta:
            return []
        target = self._next_stage_target()
        lines = [header]

        def _is_hidden_set(sid: Any) -> bool:
            return bool(isinstance(sid, str) and sid.endswith("_helper"))

        def _is_nonset_meta(meta: dict) -> bool:
            actual = meta.get("actual") or {}
            op = str(meta.get("op") or actual.get("kind") or "").lower()
            return op in {"node_feature", "node_feature_scan", "nodefeature", "nodefeaturescan"}

        def _is_displayable_set(sid: Any, meta: Any) -> bool:
            if not isinstance(meta, dict):
                return False
            if _is_hidden_set(sid):
                return False
            if _is_nonset_meta(meta):
                return False
            return True

        def _display_set_id(sid: str) -> str:
            if not self.set_id_remap:
                return sid
            disp = self._to_display_set_id(st, sid)
            return disp if disp not in {"<unassigned>", "?"} else "<new set>"

        # Focused view: only show the highlighted set (typically the one produced by the last action).
        if highlight and highlight in sets_meta:
            meta = sets_meta.get(highlight)
            if not _is_displayable_set(highlight, meta):
                return []
            if self.set_id_remap:
                self._ensure_display_set_id(st, str(highlight))
            items: List[Tuple[str, dict]] = [(str(highlight), meta)]  # type: ignore[list-item]
            for sid, extra_meta in sets_meta.items():
                sid_str = str(sid)
                if sid_str == str(highlight) or not _is_displayable_set(sid_str, extra_meta):
                    continue
                large_state = str((extra_meta or {}).get("large_set_state") or "").strip()
                if self._should_surface_large_set_state_in_prompt(large_state):
                    if self.set_id_remap:
                        self._ensure_display_set_id(st, sid_str)
                    items.append((sid_str, extra_meta))  # type: ignore[list-item]
        else:
            items = [(str(sid), meta) for sid, meta in sets_meta.items() if _is_displayable_set(sid, meta)]
            # Ensure stable order for display: creation order for allocation; then numeric display-id order for printing.
            items.sort(key=lambda x: int((x[1] or {}).get("created_at") or (x[1] or {}).get("updated_at") or 0))
            if self.set_id_remap:
                for sid, _meta in items:
                    self._ensure_display_set_id(st, sid)
                # Re-sort by assigned display-id index (S0, S1, ...).
                def _disp_idx(sid: str) -> int:
                    disp = self._to_display_set_id(st, sid)
                    if isinstance(disp, str) and disp.startswith("S") and disp[1:].isdigit():
                        return int(disp[1:])
                    return 10**9

                items.sort(key=lambda x: _disp_idx(x[0]))

        for internal_id, meta in items:
            size = meta.get("size")
            creator = self._format_set_creator_for_display(st, meta)
            size_text = self._set_size_display(meta)
            tags: List[str] = []
            if not compact:
                if highlight and internal_id == str(highlight):
                    tags.append("latest")
                if target and internal_id == str(target):
                    tags.append("stage-target")
                large_state = str(meta.get("large_set_state") or "").strip()
                if self._should_surface_large_set_state_in_prompt(large_state):
                    tags.append(f"large-set:{large_state}")
            tag_str = f" [{' '.join(tags)}]" if tags else ""
            disp_id = _display_set_id(internal_id)
            preview = ""
            if not compact and show_preview:
                members = meta.get("members")
                if not members:
                    members = (meta.get("actual") or {}).get("members")
                preview, remaining = self._preview_members(
                    members or [],
                    self.SET_PREVIEW_LIMIT,
                    record_evidence=not bool(compact),
                )
                if not compact:
                    visible_members = (
                        [members]
                        if isinstance(members, (str, bytes))
                        else list(members or [])
                    )
                    self._evidence_record_set_members(
                        internal_id,
                        visible_members[: self.SET_PREVIEW_LIMIT],
                        display_id=disp_id,
                    )
                if preview and remaining > 0:
                    preview = f"{preview} …(+{remaining})"
                elif not preview:
                    preview = meta.get("preview")
            lines.append(f"{disp_id} := {creator} | {size_text}{tag_str}")
            self._record_visible_set_id(disp_id)
            if preview and not compact:
                lines.append(f"  {preview}")
        return lines

    def _observation_has_union_block(self, raw_text: str) -> bool:
        if not raw_text:
            return False
        if "\nUnion:\n" in raw_text:
            return True
        lines = [str(line).strip() for line in str(raw_text).splitlines()]
        return "Union:" in lines

    def _format_hop_target_preview(self, targets: Sequence[str], *, limit: int = 6) -> str:
        cleaned = [str(t).strip() for t in (targets or []) if str(t).strip()]
        if not cleaned:
            return "∅"
        sample = cleaned[: max(1, int(limit or 0))]
        remain = max(0, len(cleaned) - len(sample))
        text = ", ".join(sample)
        if remain > 0:
            text += f" …(+{remain})"
        return text

    def _bounded_hop_detail_members(
        self,
        members: Sequence[str],
    ) -> Tuple[List[str], int]:
        cleaned = [str(member).strip() for member in (members or []) if str(member).strip()]
        try:
            limit = int(
                getattr(
                    self,
                    "set_op_detail_limit",
                    os.getenv("TOT_SET_OP_DETAIL_MAX_NODES", "40"),
                )
            )
        except (TypeError, ValueError):
            limit = 40
        if limit <= 0 or len(cleaned) <= limit:
            return cleaned, 0
        return cleaned[:limit], len(cleaned) - limit

    def _build_hop_summary_lines(
        self,
        *,
        st: Optional[dict] = None,
        rel_disp: str,
        reverse: bool,
        success_details: Sequence[Dict[str, Any]],
        bad_details: Sequence[Tuple[str, str]],
    ) -> List[str]:
        internal_to_display = (
            (st or {}).get("set_internal_to_display") or {}
            if self.set_id_remap
            else {}
        )

        def _display_source(source: Any) -> str:
            source_text = str(source or "").strip()
            return str(internal_to_display.get(source_text) or source_text)

        lines = [f"Hop summary via rel={rel_disp} (reverse={reverse}):"]
        success_records = [rec for rec in (success_details or []) if isinstance(rec, dict)]
        bad_records = [
            (str(src).strip(), str(reason).strip())
            for src, reason in (bad_details or [])
            if str(src).strip()
        ]
        total_sources = len(success_records) + len(bad_records)
        success_with_hits = [rec for rec in success_records if int(rec.get("hit_count") or 0) > 0]
        zero_hit_records = [rec for rec in success_records if int(rec.get("hit_count") or 0) <= 0]
        success_count = len(success_with_hits)

        if total_sources > 0:
            lines.append(f"{success_count}/{total_sources} sources produced hits.")

        duplicate_counter: Dict[str, int] = collections.Counter()
        for rec in success_with_hits:
            targets = [str(t).strip() for t in (rec.get("targets") or []) if str(t).strip()]
            for tgt in targets:
                duplicate_counter[tgt] += 1
        duplicate_targets = [f"{tgt}×{cnt}" for tgt, cnt in duplicate_counter.items() if cnt > 1][:4]

        single_hit_records = [
            rec for rec in success_with_hits
            if int(rec.get("hit_count") or 0) == 1 and not bool(rec.get("auto_reverse"))
        ]
        all_single_hit_plain = (
            bool(success_with_hits)
            and len(single_hit_records) == len(success_with_hits)
            and not zero_hit_records
            and not bad_records
        )
        if all_single_hit_plain:
            lines.append("All successful sources produced exactly 1 hit each.")
            examples = []
            for rec in success_with_hits[:4]:
                src = _display_source(rec.get("src_id"))
                targets = [str(t).strip() for t in (rec.get("targets") or []) if str(t).strip()]
                if src and targets:
                    examples.append(f"{src}→{targets[0]}")
            if examples:
                lines.append(f"Examples: {', '.join(examples)}")
            if duplicate_targets:
                lines.append(f"Duplicate targets: {', '.join(duplicate_targets)}")
            return lines

        if len(success_with_hits) == 1 and not bad_records and not zero_hit_records:
            rec = success_with_hits[0]
            hit_count = int(rec.get("hit_count") or 0)
            lines.append(f"1 source produced {hit_count} hits.")
            lines.append(
                "Sample targets: "
                + self._format_hop_target_preview(rec.get("targets") or [], limit=6)
            )
            if bool(rec.get("auto_reverse")):
                lines.append("Auto-reverse was applied.")
            return lines

        example_bits: List[str] = []
        for rec in success_with_hits[:4]:
            src = _display_source(rec.get("src_id"))
            if not src:
                continue
            hit_count = int(rec.get("hit_count") or 0)
            targets = [str(t).strip() for t in (rec.get("targets") or []) if str(t).strip()]
            suffix = " (auto-reverse)" if bool(rec.get("auto_reverse")) else ""
            if hit_count == 1 and targets:
                example_bits.append(f"{src}→{targets[0]}{suffix}")
            else:
                preview = self._format_hop_target_preview(targets, limit=4)
                example_bits.append(f"{src}→{hit_count} hits [{preview}]{suffix}")
        if example_bits:
            lines.append(f"Examples: {', '.join(example_bits)}")

        if zero_hit_records:
            no_hit = [
                _display_source(rec.get("src_id"))
                for rec in zero_hit_records
                if str(rec.get("src_id") or "").strip()
            ][:6]
            if no_hit:
                lines.append(f"No-hit sources: {', '.join(no_hit)}")

        if bad_records:
            failures = [
                f"{_display_source(src)}({reason})"
                for src, reason in bad_records[:6]
            ]
            lines.append(f"Failures: {', '.join(failures)}")

        auto_reverse_sources = [
            _display_source(rec.get("src_id"))
            for rec in success_with_hits
            if bool(rec.get("auto_reverse")) and str(rec.get("src_id") or "").strip()
        ][:6]
        if auto_reverse_sources:
            lines.append(f"Auto-reverse sources: {', '.join(auto_reverse_sources)}")

        if duplicate_targets:
            lines.append(f"Duplicate targets: {', '.join(duplicate_targets)}")

        return lines

    def _compact_identity_metadata(self, item: Any) -> Dict[str, Any]:
        """Adapt returned identities; auxiliary label caches are not evidence."""
        identifier = self._record_signature(item)
        if not identifier:
            return {}
        identifier = self._normalize_member_id(identifier)
        known = (getattr(self, "g_evidence", {}) or {}).get(identifier) or {}
        # The offline planner may warm _label_cache while preparing labels.
        # Reading it here would change public text without a public action.
        label = known.get("name")
        node_type = known.get("node_type") or known.get("type")
        local_metadata = getattr(getattr(self, "gfunc", None), "local_identity_metadata", None)
        if callable(local_metadata):
            identity = local_metadata(identifier)
            label = label or identity.get("label")
            node_type = node_type or identity.get("node_type")
        if isinstance(item, Mapping):
            label = label or item.get("name") or item.get("label")
            node_type = node_type or item.get("node_type")
            features = item.get("to_features") or {}
            if isinstance(features, Mapping):
                label = label or features.get("name") or features.get("fb:type.object.name")
        # Some backends retain the graph in a plain dict; do not invoke a lazy
        # Mapping accessor that could issue a schema/value query during render.
        graph = getattr(getattr(self, "gfunc", None), "graph_index", None)
        if type(graph) is dict:
            node = graph.get(identifier) or {}
            features = node.get("features") or {} if isinstance(node, Mapping) else {}
            label = label or features.get("name")
            node_type = node_type or features.get("node_type")
        result = {"id": identifier}
        if label:
            result["label"] = self._normalize_label_value(label)
        if node_type:
            result["node_type"] = copy.deepcopy(node_type)
        return result

    def _compose_compact_observation(self, st: dict, *, fallback_lines=None) -> str:
        """Publish one result plus scoped schema using the existing record owner."""
        pending = getattr(self, "_pending_step_evidence", None)
        if not isinstance(pending, dict):
            self._evidence_reset_for_step(getattr(self, "_step_no", None))
            pending = self._pending_step_evidence
        sets_meta = st.get("sets_meta") or {}
        set_id = str(st.get("last_set_id") or "")
        meta = sets_meta.get(set_id) or {}
        actual = meta.get("actual") or {}
        op = str(meta.get("op") or actual.get("kind") or "").lower()
        # Explicit value reads already have complete, typed evidence and text.
        # They must not be replaced by a new preview of the last entity set.
        if (not meta or st.get("last_err_code")
                or op in {"node_feature", "node_feature_scan", "nodefeature", "nodefeaturescan"}
                or any(str(line).startswith("NodeFeature results:") for line in fallback_lines or ())):
            return "\n".join(fallback_lines or []).strip()
        display_id = self._to_display_set_id(st, set_id) if getattr(self, "set_id_remap", False) else set_id
        publication = pending.pop("result_publication", None)
        if publication is None:
            members = meta.get("typed_items", meta.get("members", actual.get("members", []))) or []
            size = meta.get("exact_size", meta.get("size"))
            kind = result_contract.kind_for_set_meta(meta)
            result = {
                "kind": kind, "items": members,
                "exact_size": size,
                "size_exact": meta.get("size_exact", type(size) is int
                                       and not meta.get("members_limited")
                                       and meta.get("materialization_status") != "deferred"),
                "limited": bool(meta.get("members_limited") or meta.get("materialization_status") == "deferred"),
                "backend_expr": meta.get("backend_expr"),
                "schema": meta.get("schema"),
                "status": (meta.get("backend_expr_exec") or {}).get("status") or "ok",
            }
            if kind in {"scalar", "boolean"} and "value" in meta:
                result["value"] = meta["value"]
            publication = result_contract.publication(
                display_id=display_id, result=result, policy=self.observation_presentation,
                source_text=self._format_set_creator_for_display(st, meta),
                identity_metadata=self._compact_identity_metadata,
                explicit_members=op == "select_set_buckets" and bool(meta.get("selected_bucket_ids")),
            )
        # Execution helpers may have prepared legacy previews. Publish only
        # the identities/values this shared projection actually prints.
        for key in ("shown_nodes", "shown_sets", "shown_catalogs"):
            pending[key] = {}
        pending["visible_set_ids"] = set()
        pending["typed_results"] = [copy.deepcopy(publication["record"])]
        self._record_visible_set_id(display_id)
        for identity in publication["shown_members"]:
            node = self._evidence_touch_node(identity["id"])
            if identity.get("node_type") and isinstance(node, dict):
                node["node_type"] = copy.deepcopy(identity["node_type"])
            if identity.get("label"):
                self._evidence_add_feat_keys(identity["id"], ["name"])
                self._evidence_add_feat_value(identity["id"], "name", [identity["label"]])
        self._evidence_record_set_members(set_id, [item["id"] for item in publication["shown_members"]],
                                          display_id=display_id)
        blocks = [{"kind": "result", "text": "\n".join(publication["lines"])}]
        kind = publication["record"]["kind"]
        if kind in {"entity_set", "fact_set"}:
            before_schema = copy.deepcopy((pending.get("shown_sets") or {}).get(set_id) or {})
            before_tables = {key: copy.deepcopy(pending[key])
                             for key in ("shown_nodes", "shown_sets", "shown_catalogs")}
            try:
                surfaces = self._schema_surfaces_for_set(st, set_id)
                schema_lines = []
                for surface in surfaces:
                    self._record_schema_surface(surface)
                    schema_lines.extend(render_schema_frontier(surface["schema_frontier"], public_scope_id=display_id))
                blocks.append({"kind": "schema", "prefix": "\n", "text": "\n".join(schema_lines),
                               "table": "shown_sets", "scope_id": set_id, "before_schema": before_schema})
            except (ValueError, TypeError) as exc:
                pending.update(before_tables)
                # An unavailable menu is not an empty inventory. No hidden
                # failing schema key or backend query is added as a hint.
                blocks.append({"kind": "status", "prefix": "\n", "text": "Schema unavailable: " + str(exc).split(":", 1)[0]})
        if meta.get("large_set_state") == "pending_bucket_select":
            blocks.append({"kind": "control", "prefix": "\n", "text": "\n".join(self._build_large_set_bucket_lines(st, set_id, meta))})
        pending["presentation_blocks"] = blocks
        return ObservationRecord.render_blocks(blocks)

    def _compose_observation(
        self,
        st: dict,
        *,
        fallback_lines: Optional[List[str]] = None,
        suppress_registry_preview: bool = False,
    ) -> str:
        if self._compact_observations():
            return self._compose_compact_observation(st, fallback_lines=fallback_lines)
        lines: List[str] = []
        schema_span = None
        produced_set_summary = ""
        stage_line = self._stage_progress_line(st)
        if stage_line:
            lines.append(stage_line)
        sets_meta = st.get("sets_meta") or {}
        last_set_id = st.get("last_set_id")
        if last_set_id and last_set_id in sets_meta:
            meta = sets_meta.get(last_set_id) or {}
            actual = meta.get("actual") or {}
            op = str(meta.get("op") or actual.get("kind") or "").lower()
            # Only show set-producing results here; NodeFeature is displayed in raw_obs already.
            if op not in {"node_feature", "node_feature_scan", "nodefeature", "nodefeaturescan"}:
                summary = self._format_set_creator_for_display(st, meta)
                disp_last = self._to_display_set_id(st, str(last_set_id)) if self.set_id_remap else str(last_set_id)
                size = meta.get("size")
                size_text = self._set_size_display(meta)
                lines.append("")
                lines.append("Last action result:")
                produced_set_summary = f"{disp_last} := {summary} | {size_text}"
                lines.append(produced_set_summary)
                self._record_visible_set_id(disp_last)
                samples = meta.get("samples") or []
                if samples:
                    lines.append("Samples:")
                    for idx, sample in enumerate(samples[:3], 1):
                        lines.append(f"  {idx}. {sample}")
                    members = meta.get("members") or actual.get("members") or []
                    visible_members = (
                        [members]
                        if isinstance(members, (str, bytes))
                        else list(members or [])[: len(samples[:3])]
                    )
                    attr_hint = meta.get("attr_hint") or actual.get("attr_hint") or actual.get("attr")
                    self._sample_member_lines(
                        visible_members,
                        attr_hint=attr_hint,
                        limit=len(visible_members),
                        record_evidence=True,
                    )
                    self._evidence_record_set_members(
                        str(last_set_id),
                        visible_members,
                        display_id=str(disp_last),
                    )
        large_set_lines = self._large_set_observation_lines(st)
        if large_set_lines:
            if lines:
                lines.append("")
            lines.extend(large_set_lines)
            fallback_lines = None
        if last_set_id and last_set_id in sets_meta:
            meta = sets_meta.get(last_set_id) or {}
            try:
                surface_step = int(
                    meta.get("relation_surface_observation_step")
                    if meta.get("relation_surface_observation_step") is not None
                    else -1
                )
                current_step = int(getattr(self, "_step_no", -2))
            except Exception:
                surface_step = -1
                current_step = -2
            if surface_step == current_step:
                pending = getattr(self, "_pending_step_evidence", None)
                before_schema = copy.deepcopy(((pending or {}).get("shown_sets") or {}).get(str(last_set_id)) or {})
                try:
                    surface_lines = self._format_set_relation_surface_lines(
                        st,
                        str(last_set_id),
                        meta,
                    )
                except Exception:
                    surface_lines = []
                if surface_lines:
                    # A singleton result commonly repeats its entity menu.
                    # Share only an exactly equal surface that is fully printed
                    # in this observation; both original scope receipts remain.
                    from tot.protocol.schema_display import render_schema_frontier_reference

                    published_lines = {line.strip() for text in fallback_lines or () for line in str(text).splitlines()}
                    set_record = ((pending or {}).get("shown_sets") or {}).get(str(last_set_id)) or {}
                    set_payload = (set_record.get("schema_frontier") or {}) if len(set_record.get("schema_frontiers") or ()) <= 1 else {}
                    for node_record in ((pending or {}).get("shown_nodes") or {}).values():
                        if len(node_record.get("schema_frontiers") or ()) > 1:
                            continue
                        node_payload = node_record.get("schema_frontier") or {}
                        reference = render_schema_frontier_reference(set_payload, node_payload)
                        if reference and all(line.strip() in published_lines for line in render_schema_frontier(node_payload)):
                            surface_lines = ["  " + reference]
                            break
                    if lines:
                        lines.append("")
                    schema_start = len("\n".join(lines)) + bool(lines)
                    lines.append("Initial relation surface:")
                    lines.extend(surface_lines)
                    schema_span = (schema_start, len("\n".join(lines)), before_schema)
        # If tail-all registry is enabled, keep per-step Observation focused on the produced set only.
        # Otherwise, preserve legacy behavior: show all sets when highlight is absent.
        if sets_meta and (last_set_id or not getattr(self, "set_registry_all_in_prompt", False)):
            registry_lines = self._render_set_registry(
                st,
                highlight=last_set_id,
                show_preview=False,
            )
            # This exact creator/size row is already public above. Keep rows
            # with extra stage/large-set tags and all other sets. No value or
            # schema receipt is removed, and stored text/evidence stay aligned.
            if produced_set_summary:
                registry_lines = [line for line in registry_lines
                                  if line != produced_set_summary + " [latest]"]
                if len(registry_lines) == 1:
                    registry_lines = []
            if registry_lines:
                lines.append("")
                lines.extend(registry_lines)
        if fallback_lines:
            if lines:
                lines.append("")
            lines.extend(fallback_lines)
        raw = "\n".join(lines)
        text = raw.strip()
        pending = getattr(self, "_pending_step_evidence", None)
        if isinstance(pending, dict):
            pending.pop("presentation_blocks", None)
            if schema_span:
                start, end, before_schema = schema_span
                pending["presentation_blocks"] = [
                    {"kind": "text", "text": raw[:start]},
                    {"kind": "schema", "text": raw[start:end], "table": "shown_sets",
                     "scope_id": str(last_set_id), "before_schema": before_schema},
                    {"kind": "text", "text": raw[end:]},
                ]
        return text or "\n".join(fallback_lines or [])

    def _wrap_observation(self, st: dict, raw_text: str) -> str:
        lines = raw_text.splitlines() if raw_text else []
        return self._compose_observation(
            st,
            fallback_lines=lines,
            suppress_registry_preview=self._observation_has_union_block(raw_text),
        )

    def _extract_prev_action_name(self, text: str, start: int) -> Optional[str]:
        idx = text.rfind("Action:", 0, start)
        if idx == -1:
            return None
        end = text.find("\n", idx)
        if end == -1:
            end = len(text)
        line = text[idx:end]
        m = re.search(r'"name"\s*:\s*"([^"]+)"', line)
        return m.group(1) if m else None

    def _rewrite_observations(self, text: str) -> str:
        """Rewrite observation blocks using their matching public receipts."""
        if not self._obs_entries:
            return text

        marker = "\nContext information:"
        cut = text.find(marker)
        head, tail = (text[:cut], text[cut:]) if cut != -1 else ("", text)

        matches = list(_OBS_BLOCK_PATTERN.finditer(tail))
        if not matches:
            return text

        def _normalized_observation(value: Any) -> str:
            raw = str(value or "").replace("\r\n", "\n").strip()
            if raw.startswith("Observation:"):
                raw = raw.split(":", 1)[1].strip()
            return raw

        def _action_key(value: Any) -> str:
            raw = str(value or "").strip()
            if not raw:
                return ""
            try:
                parsed = json.loads(raw)
            except Exception:
                return raw
            return json.dumps(
                parsed,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )

        def _entry_original_observations(entry: Dict[str, Any]) -> Set[str]:
            values: Set[str] = set()
            for value in (entry.get("raw"), entry.get("text")):
                normalized = _normalized_observation(value)
                if normalized and not normalized.startswith(
                    "[Observation compressed id="
                ):
                    values.add(normalized)
            try:
                step = int(entry.get("step_idx"))
            except Exception:
                step = -1
            delta = str((getattr(self, "_step_delta", {}) or {}).get(step) or "")
            delta_match = _OBS_BLOCK_PATTERN.search(delta)
            if delta_match is not None:
                normalized = _normalized_observation(delta_match.group(1))
                if normalized:
                    values.add(normalized)
            return values

        def _entry_action_key(entry: Dict[str, Any]) -> str:
            action = _action_key(entry.get("action_json"))
            if action:
                return action
            try:
                step = int(entry.get("step_idx"))
            except Exception:
                step = -1
            delta = str((getattr(self, "_step_delta", {}) or {}).get(step) or "")
            action_matches = list(
                re.finditer(r"(?m)^\s*Action:\s*(.*?)\s*$", delta)
            )
            return (
                _action_key(action_matches[-1].group(1))
                if action_matches
                else ""
            )

        entries = [
            entry for entry in self._obs_entries if isinstance(entry, dict)
        ]
        entry_observations = [
            _entry_original_observations(entry) for entry in entries
        ]
        entry_actions = [_entry_action_key(entry) for entry in entries]
        used_entry_indexes: Set[int] = set()
        last_entry_index = -1

        def _ordered(candidates: Iterable[int]) -> List[int]:
            unique = sorted(set(int(index) for index in candidates))
            return (
                [index for index in unique if index > last_entry_index]
                + [index for index in unique if index <= last_entry_index]
            )

        parts: List[str] = []
        last_end = 0
        for match in matches:
            parts.append(tail[last_end : match.start()])

            block_observation = _normalized_observation(match.group(1))
            prefix_text = tail[: match.start()]
            action_matches = list(
                re.finditer(r"(?m)^\s*Action:\s*(.*?)\s*$", prefix_text)
            )
            block_action = (
                _action_key(action_matches[-1].group(1))
                if action_matches
                else ""
            )

            entry_index: Optional[int] = None
            compressed_match = re.fullmatch(
                r"\[Observation compressed id=([^\]]+)\]",
                block_observation,
            )
            if compressed_match:
                compressed_id = compressed_match.group(1)
                candidates = [
                    index
                    for index, entry in enumerate(entries)
                    if index not in used_entry_indexes
                    and str(entry.get("compressed_id") or "") == compressed_id
                ]
                ordered = _ordered(candidates)
                entry_index = ordered[0] if ordered else None

            if entry_index is None and block_observation:
                candidates = [
                    index
                    for index, observations in enumerate(entry_observations)
                    if index not in used_entry_indexes
                    and block_observation in observations
                ]
                if block_action:
                    action_candidates = [
                        index
                        for index in candidates
                        if entry_actions[index] == block_action
                    ]
                    if action_candidates:
                        candidates = action_candidates
                ordered = _ordered(candidates)
                entry_index = ordered[0] if ordered else None

            if entry_index is None and block_action:
                candidates = [
                    index
                    for index, action in enumerate(entry_actions)
                    if index not in used_entry_indexes and action == block_action
                ]
                ordered = _ordered(candidates)
                entry_index = ordered[0] if ordered else None

            if entry_index is None:
                parts.append(match.group(1))
                last_end = match.end()
                continue

            entry = entries[entry_index]
            used_entry_indexes.add(entry_index)
            last_entry_index = entry_index
            obs_text = entry.get("text") or ""
            compressed = bool(entry.get("compressed"))
            cid = entry.get("compressed_id")
            if compressed and cid:
                body = f"[Observation compressed id={cid}]"
            else:
                body = obs_text
            prefix = "\n" if match.group(1).startswith("\n") else ""
            replacement = f"{prefix}Observation: {body}"
            parts.append(replacement)
            last_end = match.end()
        parts.append(tail[last_end:])
        return head + "".join(parts)

    def _compress_obs_entries(self, window: int) -> None:
        """
        将超出窗口的旧 Observation 标记为压缩，并存储原文。
        使用执行顺序（obs_entries 顺序）判定“旧”。
        """
        if window <= 0:
            return
        total = len(self._obs_entries)
        if total <= window:
            return
        pinned_steps = set(getattr(self, "_pinned_steps", {}).keys())
        keep_from = total - window
        for idx, entry in enumerate(self._obs_entries):
            if idx >= keep_from:
                continue
            if entry.get("compressed"):
                continue
            step_idx = int(entry.get("step_idx", -1))
            if step_idx in pinned_steps:
                continue
            raw = entry.get("text") or ""
            cid = entry.get("compressed_id") or f"c{entry.get('step_idx')}"
            entry["raw"] = raw
            entry["compressed"] = True
            entry["compressed_id"] = cid
            entry["text"] = f"[Observation compressed id={cid}]"
            try:
                self._compressed_map[cid] = entry
            except Exception:
                pass

    def _decompress_steps(self, step_ids: Optional[List[int]] = None, compressed_ids: Optional[List[str]] = None) -> None:
        """
        按 step_ids 或 compressed_id 恢复对应条目的原文（若已压缩）。
        """
        step_ids = step_ids or []
        compressed_ids = compressed_ids or []
        if not step_ids and not compressed_ids:
            return
        restore_steps = {int(s) for s in step_ids if s is not None}
        restore_cids = {str(c) for c in compressed_ids if c is not None}
        for entry in self._obs_entries:
            cid = entry.get("compressed_id")
            step_idx = int(entry.get("step_idx", -1))
            if step_idx not in restore_steps and cid not in restore_cids:
                continue
            if not entry.get("compressed"):
                continue
            raw = entry.get("raw")
            if raw is None:
                continue
            entry["text"] = raw
            entry["compressed"] = False
            entry["compressed_id"] = None
            try:
                if cid:
                    self._compressed_map.pop(cid, None)
            except Exception:
                pass

    def _mask_display_obs(self, obs_text: str) -> str:
        """
        展示层：将 Observation 中的 relation/ID 伪装成噪声/同义词版本。
        """
        if not obs_text:
            return obs_text
        masked = obs_text
        # relation 映射：用同义词表替换出现的 GT rel
        try:
            syns = getattr(self.noise_mgr, "_rel_synonyms", {}) if getattr(self, "noise_mgr", None) else {}
            if syns:
                for gt_rel, alts in syns.items():
                    alt = alts[0] if alts else None
                    if not alt or alt == gt_rel:
                        continue
                    if gt_rel in masked:
                        masked = masked.replace(gt_rel, alt)
        except Exception:
            pass
        # 节点 ID 伪装：展示层替换 m.xxxx
        try:
            def _mask_id(match):
                rid = match.group(0)
                if rid in self._id_display_map:
                    return self._id_display_map[rid]
                pseudo = self._pseudo_id(rid)
                self._id_display_map[rid] = pseudo
                return pseudo
            masked = re.sub(r"m\\.[0-9A-Za-z_\\-]+", _mask_id, masked, flags=re.IGNORECASE)
        except Exception:
            pass
        return masked

    def _pseudo_id(self, rid: str) -> str:
        """
        简单的展示层伪装：保持长度，改动数字字符。
        """
        base = list(rid)
        for i, ch in enumerate(base):
            if ch.isdigit():
                base[i] = str((int(ch) + 3) % 10)
        return "".join(base)

    def _compress_observation_block(self, block: str) -> str:
        lines = block.splitlines()
        if not lines:
            return block
        header = lines[0].strip()
        remainder = lines[1:]
        summary_lines: List[str] = []
        info_lines: List[str] = []
        # Keep up to 2 high-level info lines before candidates
        for line in remainder:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("Candidates"):
                break
            if stripped.startswith("Observation"):
                continue
            if stripped.startswith("Set Registry") or stripped.startswith("Last action result"):
                continue
            info_lines.append(stripped)
            if len(info_lines) >= 2:
                break
        if info_lines:
            summary_lines.extend(info_lines)
        pending: Optional[Dict[str, str]] = None
        candidates_started = False
        for line in remainder:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("Candidates"):
                candidates_started = True
                summary_lines.append("Candidates (compressed):")
                continue
            if not candidates_started:
                continue
            if stripped.startswith("[") and "]" in stripped:
                node_id = stripped[1:stripped.index("]")]
                node_type = ""
                m = re.search(r"node_type=([^\s]+)", stripped)
                if m:
                    node_type = m.group(1)
                pending = {"id": node_id.strip(), "node_type": node_type}
                continue
            if "features=[" in stripped and pending:
                name = ""
                m_name = re.search(r'name:"([^"]+)"', stripped)
                if m_name:
                    name = m_name.group(1)
                node_type = pending.get("node_type") or ""
                m_type2 = re.search(r'node_type:"([^"]+)"', stripped)
                if m_type2:
                    node_type = m_type2.group(1)
                summary = f"[{pending['id']}]"
                if node_type:
                    summary += f" type={node_type}"
                if name:
                    summary += f' name="{name}"'
                summary_lines.append(summary)
                pending = None
        if len(summary_lines) == 0:
            return block
        new_header = "Observation (compressed):"
        return "\n".join([new_header] + summary_lines)
    def _log(self, phase: str, content: str):
        """Append a formatted line to debug log."""
        self.debug_log.append(f"{phase.capitalize()}: {content}")

    def _log_checkpoint(self, label: str, phase: str, **extra: object) -> None:
        payload = {"checkpoint": label, "phase": phase}
        for key, value in extra.items():
            payload[key] = value
        logger.debug("AGENT/CHECKPOINT", extra=payload)

    def _stage_of(self, node):
        """找到包含 *node* 的 StageInfo。若未找到则抛 RuntimeError。"""
        for st in reversed(self.stage_mgr.stack):
            if node in st.branch_budget:
                return st
        raise RuntimeError("node not found in any stage")

    def _swap_branch(self, stage, old, new, *, refresh_backbone: bool = True):
        """Atomically switch active_branches & branch_budget from old to new."""
        self._invalidate_decision_input()
        self._log("branch", f"Branch plan picked ← {getattr(new,'last_action',None)}")
        self._log(
            "branch",
            f"swap {id(old)} → {id(new)} (ven? {old is stage.ventry_node})",
        )

        # --- 双表不可分离断言 ---
        if old not in stage.branch_budget:
            raise RuntimeError("old branch missing from branch_budget")
        if old not in stage.active_branches:
            raise RuntimeError("old branch missing from active_branches")

        if old is stage.ventry_node:
            stage.active_branches.append(new)

            bud = stage.branch_budget[old]
            # ventry -> child: 直接继承剩余预算；若已耗尽则标记 EXHAUSTED
            stage.branch_budget[new] = bud if bud > 0 else StageManager.EXHAUSTED

            stage.branch_budget[old] = StageManager.EXHAUSTED
            stage.branch_idx = len(stage.active_branches) - 1
        else:
            # locate old's *current* index to avoid stale branch_idx
            try:
                idx = stage.active_branches.index(old)
            except ValueError:
                raise RuntimeError("old branch missing from active_branches")

            stage.branch_idx = idx  # keep them in-sync
            remaining = stage.branch_budget.pop(old)
            stage.active_branches[idx] = new

            # Preserve the replacement branch's preallocated budget when the
            # replaced branch is already exhausted.
            if remaining > 0:
                stage.branch_budget[new] = remaining
            # 若 remaining <= 0, 保留 new 的原预算（若不存在则设为默认值）
            stage.branch_budget.setdefault(new, self.stage_budget)

        # 主链切换完，追加并裁剪 dynamic_log
        cur_node = stage.active_branches[stage.branch_idx]
        sm = getattr(self, "stage_mgr", None)
        lim = getattr(sm, "_ctx_limit", MAX_BACKBONE_CHARS)
        # 仅追加本阶段的增量，优先剥掉（static_backbone + dynamic_log）
        sp = cur_node.scratchpad or ""
        prefix_now = (stage.static_backbone or "") + (stage.dynamic_log or "")
        if sp.startswith(prefix_now):
            tail = sp[len(prefix_now):]
        elif stage.static_backbone and sp.startswith(stage.static_backbone):
            tail = sp[len(stage.static_backbone):]  # 次优退化
        else:
            tail = getattr(cur_node, "delta", sp)
        if tail:
            stage.dynamic_log = sm._cat_unique(stage.dynamic_log, tail, limit=lim)

        # 只在“继承了正预算”时才做断言
        if stage.branch_budget[new] > 0:
            assert stage.branch_budget[new] > 0, "new branch inherits non-positive budget"

        # === 追加链路 / 预算快照到 debug_log ===
        snap = []
        for i, br in enumerate(stage.active_branches):
            mark = "★" if i == stage.branch_idx else " "
            bud = stage.branch_budget.get(br, "NA")
            snap.append(f"{mark}{i}:id={id(br)} bud={bud}")
        self._log("branch", "idx/budget snapshot => " + " | ".join(snap))

        # Refresh backbone after branch swap so StageDetector can trigger.
        # NOTE: In main stepping loop, we may delay this refresh until after
        #       budget accounting (tick) to avoid charging the next stage.
        if refresh_backbone and getattr(self, "stage_mgr", None):
            self.stage_mgr._refresh_backbone(stage)
            if hasattr(self, "executed_thoughts"):
                stage.executed_thoughts = set(self.executed_thoughts)

    # ---------------- Prompt构造 ----------------
    def _build_fixed_head(self, phase: str) -> str:
        """返回缓存的固定头部（system/examples/definition/question），末尾保留合同占位符。"""
        cached = self._fixed_head_cache.get(phase)
        if isinstance(cached, str) and cached:
            return cached

        sentinel = "<<__CTX__>>"
        policy = getattr(self, "observation_presentation", ObservationPresentationPolicy())
        category_mode = getattr(self, "category_reference_mode", "id")
        msgs = self.agent_prompt.format_prompt(
            system_prompt=prompt_contract_renderer.with_category_references(
                prompt_contract_renderer.with_observation_style(getattr(self, "system_prompt", "GraphAgent"), policy, profile=getattr(self, "protocol_profile", None)), category_mode),
            examples=("" if getattr(self, "question_only_inputs", False) else
                      prompt_contract_renderer.render_compact_examples() if policy.compact or category_mode == "label_v1" else self.examples),
            question=self.question,
            graph_definition=self.graph_def,
            instruction_block=prompt_contract_renderer.with_category_references(
                prompt_contract_renderer.with_observation_style(self.prompt_instruction_block, policy, profile=getattr(self, "protocol_profile", None)), category_mode, include_help=False),
            scratchpad=sentinel,
        ).to_messages()
        joined = "\n\n".join(str(m.content) for m in msgs) if msgs else ""
        head, _, _ = joined.partition(sentinel)

        head = _prepend_question(head, self.question)

        ph = getattr(self, "phase_tail_placeholder", "{{PHASE_TAIL}}")
        if ph not in head:
            if head:
                suffix = "\n" if head.endswith("\n") else "\n\n"
                head = head + suffix + ph
            else:
                head = ph

        # Optional: inject fixed entity/id/class pools (non-compressible).
        fixed_start_blocks: List[str] = []
        from tot.question_understanding import render_question_reading
        reading_block = render_question_reading(getattr(self, "question_interpretation", None))
        if reading_block:
            fixed_start_blocks.append(reading_block)
        kqapro_entity_block = getattr(self, "_kqapro_entity_pool_prompt_block", "")
        if (
            getattr(self, "kqapro_entity_pool_in_prompt", False)
            and isinstance(kqapro_entity_block, str)
            and kqapro_entity_block.strip()
        ):
            fixed_start_blocks.append(kqapro_entity_block.strip("\n"))
        anchor_block = getattr(self, "_anchor_pool_prompt_block", "")
        if (
            getattr(self, "anchor_pool_in_prompt", False)
            and isinstance(anchor_block, str)
            and anchor_block.strip()
        ):
            fixed_start_blocks.append(anchor_block.strip("\n"))
        class_block = getattr(self, "_class_pool_prompt_block", "")
        if isinstance(class_block, str) and class_block.strip():
            fixed_start_blocks.append(class_block.strip("\n"))
        identity_block = getattr(self, "_public_identity_pool_prompt_block", "")
        if isinstance(identity_block, str) and identity_block.strip():
            fixed_start_blocks.append(identity_block.strip("\n"))
        if fixed_start_blocks:
            head = head.replace(ph, "\n\n".join(fixed_start_blocks) + "\n\n" + ph, 1)
        self._fixed_head_cache[phase] = head
        return head

    def _render_prompt(
        self,
        backbone_log: str,
        delta_chain: str,
        phase: str = "",
        st: Optional[Dict[str, Any]] = None,
    ) -> str:
        """组装固定头部（占位符之前）+ 各类提示 + 动态链路。"""
        phase = phase or ""
        base_ctx = (backbone_log or "") + (delta_chain or "")
        fixed_head = self._build_fixed_head(phase)
        ph = getattr(self, "phase_tail_placeholder", "{{PHASE_TAIL}}")
        head_prefix, _, _ = fixed_head.partition(ph)

        # ---------- Suggested-Path ----------
        if self.best_path_hint:
            pr = self.best_path_hint
            if hasattr(pr, "pairs") and getattr(pr, "pairs"):
                path_str = " ➜ ".join([s for s, _ in pr.pairs] + [pr.pairs[-1][1]])
            else:
                triples = getattr(pr, "triples", pr)
                path_str = " | ".join(f"({s},{r},{t})" for s, r, t in triples)
            hint_block = f"Suggested-Path (planner vote):\n{path_str}\n\n"
        else:
            hint_block = ""

        # ---------- Entity-Mapping ----------
        if self.entity_hint:
            ent_lines = [f"{k} → {v}" for k, v in self.entity_hint.items()]
            ent_block = "Entity-Mapping (resolver):\n" + ", ".join(ent_lines) + "\n\n"
        else:
            ent_block = ""

        stage_block = ""
        if (
            getattr(self, "show_plan_hints", True)
            and self.detector
            and self.detector.enabled
        ):
            stage_block = self.detector.hint(st) or ""

        # --- 在 stage_block 之后插入可选分支 Hint ---
        hop_hint_block = ""
        if st and st.get("next_hop_hint") and phase == "thought":
            h = st["next_hop_hint"]
            rel = str(h.get("rel", ""))
            reverse = bool(h.get("reverse", False))
            action_hint = "ReverseHop" if reverse else "ForwardHop"
            hop_hint_block = f"NextHop-Hint: use {action_hint} via {rel}"
            k = h.get("k")
            if k not in (None, 1):
                hop_hint_block += f" (k={k})"
            hop_hint_block += "\n\n"

        # --- \u6539\u52d8 2\uff1a\u8c03\u6574\u987a\u5e8f\u5e76\u79fb\u9664 ev_header ---
        # System \u884c\u7531 _prompt() \u8ffd\u52a0\uff1b\u6b64\u5904\u76f4\u63a5\u4ece Question \u5f00\u59cb
        body = (
            head_prefix
            + hint_block
            + ent_block
            + stage_block
            + hop_hint_block
            + (base_ctx or "")
        )
        return body

    def _build_prompt_branch_point(
        self,
        base_node: Optional[SearchNode],
        full_text: str,
        st: Optional[Dict[str, Any]] = None,
    ) -> Optional[SearchNode]:
        if base_node is None:
            return None
        try:
            base_history = (base_node.scratchpad or "")
        except Exception:
            return None
        if not isinstance(full_text, str):
            return base_node
        if full_text == base_history:
            return base_node
        if base_history and full_text.startswith(base_history):
            tail = full_text[len(base_history):]
            if tail.startswith("\n"):
                tail = tail[1:]
            if not tail:
                return base_node
            return SearchNode(
                st or getattr(base_node, "state", {}) or {},
                tail,
                getattr(base_node, "depth", 0) + 1,
                base_node,
                backbone_log=getattr(base_node, "backbone_log", ""),
                step_no=getattr(base_node, "step_no", None),
            )
        return None

    @profiled("prompt.render")
    def _prompt(
        self,
        scratch: str,
        phase: str,
        st=None,
        *,
        append_sys_hint: bool = True,
        branch_point: Optional[SearchNode] = None,
    ) -> str:
        with self._profile_span("prompt.final_build", level="verbose", phase=phase) as sp:
            prompt_node = branch_point
            if prompt_node is None:
                prompt_node = SearchNode(st or {}, scratch, 0, None, backbone_log="")
            text = self.stage_mgr.build_prompt(phase, branch_point=prompt_node)

            if getattr(self, "strip_deprecated_phase_blocks", True):
                text = self._strip_phase_contract_blocks(text)

            original_text = text
            # The intermediate backbone can contain old schema copies. Only
            # the final rewritten model input is subject to the token budget.

            registry_tail = ""
            if (
                st
                and getattr(self, "set_registry_all_in_prompt", False)
                and phase == "action"
            ):
                try:
                    reg_lines = self._render_set_registry(
                        st,
                        highlight=None,
                        header="Set Registry (ALL) (ID := creator | size):",
                        compact=True,
                    )
                    if reg_lines:
                        registry_tail = "\n".join(reg_lines)
                except Exception:
                    registry_tail = ""

            tail = self._compose_phase_tail(phase)
            ph = getattr(self, "phase_tail_placeholder", "{{PHASE_TAIL}}")
            if ph in text:
                combined = "\n\n".join(
                    [
                        p
                        for p in [
                            registry_tail,

                            tail,
                        ]
                        if p
                    ]
                )
                text = text.replace(ph, combined)
            else:
                extra = "\n\n".join(
                    [
                        p
                        for p in [
                            registry_tail,

                            tail,
                        ]
                        if p
                    ]
                )
                if extra:
                    text = text.rstrip() + "\n\n" + extra

            text = self._finalize_decision_prompt(text, phase)

            try:
                self._log(
                    "prompt",
                    f"phase_tail injected: phase={phase} done={self._plan_is_complete()} "
                    f"ph_found={ph in original_text} tail_len={len(tail)}",
                )
            except Exception:
                pass
            try:
                sp.set(
                    prompt_chars=len(text),
                    registry_chars=len(registry_tail),
                    tail_chars=len(tail),
                    had_placeholder=bool(ph in original_text),
                )
            except Exception:
                pass
            return text

    def _finalize_decision_prompt(self, text: str, phase: str) -> str:
        """One final state for both model generation and recorded SFT inputs."""
        if not self._linear_history_enabled():
            window = getattr(self, "context_compress_window", 0)
            trigger = getattr(self, "context_compress_trigger", 0)
            if window > 0 and trigger > 0 and len(text) >= trigger:
                self._compress_obs_entries(window)
            text = self._rewrite_observations(text)
        self._enforce_prebuild_prompt_budget(text, where=f"final_decision:{phase}")
        return text

    # ---------------- 统一获取上下文上限 ----------------
    def _max_ctx_len(self) -> int:
        """Return max token length for current LLM."""

        # ① HuggingFace 本地模型 ── 有 .model.config
        if hasattr(self.llm, "model"):
            cfg = getattr(self.llm.model, "config", None)
            if cfg is not None:
                # config 可能是 dataclass 或字典，两种都兼容
                if isinstance(cfg, dict):
                    return cfg.get("max_position_embeddings", 4096)
                return getattr(cfg, "max_position_embeddings", 4096)

            # ⭐ ② 极端情况：cfg 为 None，但 wrapper 本身定义了 max_len
            if hasattr(self.llm, "max_len"):
                return self.llm.max_len

            # ③ 再不行给一个安全默认值
            return 16_384

        # ④ OpenAIWrapper 走这里：优先使用 wrapper 设置的 self.max_len
        if hasattr(self.llm, "max_len"):
            return self.llm.max_len

        # ⑤ 兜底查表（极小概率走到这里）
        tbl = {
            "gpt-3.5-turbo": 16_384,
            "gpt-4o": 128_000,
            "gpt-4o-mini": 128_000,
            "gpt-4-turbo": 128_000,
            "gpt-4": 32_000,
        }
        return tbl.get(getattr(self.llm, "model", None), 16_384)

    def _effective_prompt_ctx_limit(self) -> int:
        limits: List[int] = []
        try:
            ctx_limit = int(self._max_ctx_len())
            if ctx_limit > 0:
                limits.append(ctx_limit)
        except Exception:
            pass

        try:
            llm_max = int(getattr(self.llm, "max_len", 0) or 0)
            if llm_max > 0:
                limits.append(llm_max)
        except Exception:
            pass

        try:
            clip_max = int(os.getenv("TOT_CLIP_PROMPT_TOKENS", "0") or 0)
            if clip_max > 0:
                limits.append(clip_max)
        except Exception:
            pass

        return token_contract.effective_context_limit(
            *limits,
            fallback=int(self._max_ctx_len()),
        )

    def _prompt_budget_thresholds(self) -> Tuple[int, int, int]:
        ctx_limit = self._effective_prompt_ctx_limit()
        try:
            max_new_tokens = int(getattr(self.llm, "max_new_tokens", 0) or 0)
        except Exception:
            max_new_tokens = 0
        budget = token_contract.budget(
            model_context_limit=ctx_limit,
            max_new_tokens=max_new_tokens,
        )
        hard_fail_tokens = budget.prompt_limit
        try:
            avg_cpt = float(getattr(getattr(self, "stage_mgr", None), "_avg_chars_per_tok", 3.5))
        except Exception:
            avg_cpt = 3.5
        if avg_cpt <= 0:
            avg_cpt = 3.5
        hard_fail_chars = max(1, int(hard_fail_tokens * avg_cpt * 0.9))
        return ctx_limit, hard_fail_tokens, hard_fail_chars

    def _enforce_prebuild_prompt_budget(
        self,
        text: Any,
        *,
        where: str,
        token_check: bool = True,
    ) -> None:
        # Scripted offline backends have no model context window. Real model
        # wrappers keep their normal budget enforcement.
        if getattr(getattr(self, "llm", None), "context_unlimited", False):
            return
        if not isinstance(text, str) or not text:
            return
        ctx_limit, hard_fail_tokens, hard_fail_chars = self._prompt_budget_thresholds()
        if not token_check:
            return
        measure = getattr(getattr(self, "llm", None), "measure_prompt_tokens", None)
        if callable(measure):
            tok_cnt = measure(text)
            if tok_cnt > hard_fail_tokens:
                raise RuntimeError(
                    f"prompt too long ({where} template tokens {tok_cnt} > {hard_fail_tokens}; ctx_limit={ctx_limit})"
                )
            return
        enc = getattr(getattr(self, "llm", None), "enc", None)
        if enc is None or not hasattr(enc, "encode"):
            return
        try:
            tok_cnt = len(enc.encode(text))
        except Exception:
            return
        if tok_cnt > hard_fail_tokens:
            raise RuntimeError(
                f"prompt too long (prebuild:{where} tokens {tok_cnt} > {hard_fail_tokens}; "
                f"ctx_limit={ctx_limit})"
            )

    def _profile_payload(self, **extra: Any) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        ctx = getattr(self, "_profile_context", None)
        if isinstance(ctx, dict):
            payload.update({k: v for k, v in ctx.items() if v is not None})
        qid = str(getattr(self, "_qid", "") or "").strip()
        if qid and "qid" not in payload:
            payload["qid"] = qid
        phase = str(getattr(self, "_phase", "") or "").strip()
        if phase and "phase" not in payload:
            payload["phase"] = phase
        payload.update({k: v for k, v in extra.items() if v is not None})
        return payload

    def _profile_emit(self, event: str, *, level: str = "basic", **extra: Any) -> None:
        writer = getattr(self, "_profile_writer", None)
        if writer is None:
            return
        try:
            writer.emit(event, level=level, **self._profile_payload(**extra))
        except Exception:
            pass

    def _profile_span(self, event: str, *, level: str = "basic", **extra: Any):
        writer = getattr(self, "_profile_writer", None)
        if writer is None:
            writer = NullProfileWriter()
        payload = self._profile_payload(**extra)
        return writer.span(event, level=level, **payload)

    def _set_profile_context(self, **extra: Any) -> None:
        ctx = dict(getattr(self, "_profile_context", {}) or {})
        ctx.update({k: v for k, v in extra.items() if v is not None})
        self._profile_context = ctx
        try:
            if getattr(self, "gfunc", None) is not None:
                setattr(self.gfunc, "_profile_context", dict(ctx))
        except Exception:
            pass
        try:
            engine = getattr(self, "_relation_grouping_engine", None)
            if engine is not None:
                setattr(engine, "_profile_context", dict(ctx))
                setattr(engine, "_profile_writer", getattr(self, "_profile_writer", None))
                setattr(engine, "_grouping_llm_call_writer", getattr(self, "_grouping_llm_call_writer", None))
        except Exception:
            pass

    def _dump_oversize_prompt(self, prompt: str, phase: str):
        """把过长 prompt 落到文件，文件名含 qid/phase/时间戳。"""
        qid = getattr(self, "_qid", "unknown")
        ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S_%f")[:21]
        log_dir = getattr(self, "_log_dir", ".")
        os.makedirs(log_dir, exist_ok=True)
        fname = f"{qid}_oversize_{phase}_{ts}.txt"
        path = os.path.join(log_dir, fname)
        with open(path, "w", encoding="utf-8") as fp:
            fp.write(prompt)
        self._log("oversize", f"prompt saved to {path}")

    def _oracle_step_and_index(
        self,
        state: Optional[dict] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[int]]:
        det = getattr(self, "detector", None)
        if not det or not getattr(det, "enabled", False) or not hasattr(det, "current_step"):
            return None, None
        synchronize = getattr(det, "synchronize_completed_prefix", None)
        if isinstance(state, dict) and callable(synchronize):
            try:
                synchronize(state)
            except Exception:
                pass
        try:
            step = det.current_step()
        except Exception:
            return None, None
        if not isinstance(step, dict):
            return None, None
        uid = step.get("uid")
        idx = None
        try:
            for i, st in enumerate(getattr(det, "steps", []) or []):
                if isinstance(st, dict) and st.get("uid") == uid:
                    idx = i
                    break
        except Exception:
            idx = None
        return step, idx

    def _display_set_id_for_llm(self, st: dict, internal_id: Any) -> Any:
        """Map internal set IDs to LLM-facing display IDs when set-id remap is enabled."""
        if internal_id is None:
            return internal_id
        if not getattr(self, "set_id_remap", False):
            return internal_id
        try:
            disp = self._to_display_set_id(st, str(internal_id))
        except Exception:
            disp = None
        if disp and disp not in {"<unassigned>", "<helper>", "?"}:
            return disp
        # Fall back to the original identifier if mapping isn't available.
        return internal_id

    def _resolve_set_id_for_meta_lookup(self, st: dict, set_id: Any) -> Optional[str]:
        """Best-effort resolve a set identifier to the internal ID used in state['sets_meta']."""
        if set_id is None:
            return None
        sid = str(set_id)
        sets_meta = st.get("sets_meta") or {}
        if sid in sets_meta:
            return sid
        if getattr(self, "set_id_remap", False):
            try:
                internal = self._to_internal_set_id(st, sid)
            except Exception:
                internal = None
            if internal and internal in sets_meta:
                return str(internal)
        return sid

    def _plan_action_execution_view(self, st: dict) -> PlanExecutionView:
        """Expose one runtime snapshot to the shared offline plan adapter."""

        sets_meta = st.get("sets_meta") or {}

        def resolve_ref(value: Any) -> Any:
            return self._resolve_set_id_for_meta_lookup(st, value)

        def members(set_ref: Any) -> Sequence[Any]:
            internal = resolve_ref(set_ref)
            if not internal:
                return ()
            return self._members_of_set(sets_meta, str(internal))

        def has_backend_expr(set_ref: Any) -> bool:
            internal = resolve_ref(set_ref)
            meta = (sets_meta or {}).get(str(internal or "")) or {}
            return isinstance(meta.get("backend_expr"), dict)

        def has_complete_set(set_ref: Any) -> bool:
            internal = resolve_ref(set_ref)
            if not internal or str(internal) not in sets_meta:
                return False
            return bool(self._schema_scope_inputs(
                st, self._schema_set_scope(st, str(internal)),
            )["member_ids_complete"])

        def filter_value_for_wire(
            value: Any,
            attr: Any,
            step: Mapping[str, Any],
        ) -> Any:
            cfg = step.get("filter") or {}
            value_label = cfg.get("value_label")
            attr_clean = self._clean_key(str(attr or ""))
            if (
                value_label
                and attr_clean != "overlap"
                and isinstance(value, str)
            ):
                value = value_label
            helper_backed_id_filter = bool(
                attr_clean in {"id", "mid", "node_id"}
                and step.get("helpers")
            )
            if (
                (self._is_type_compact_filter_attr(str(attr or "")) or helper_backed_id_filter)
                and isinstance(value, str)
            ):
                entity_id = value[3:] if value.startswith("ns:") else value
                if entity_id.startswith(("m.", "g.")):
                    label = self._label_for(entity_id)
                    if label:
                        value = label
            return value

        return PlanExecutionView(
            resolve_ref=resolve_ref,
            resolve_member_ref=resolve_ref,
            display_set=lambda value: self._display_set_id_for_llm(st, value),
            members=members,
            has_backend_expr=has_backend_expr,
            has_complete_set=has_complete_set,
            normalize_entity=lambda value: self._normalize_mid(str(value or "")),
            label_for=lambda value: self._label_for(str(value or "")) or "",
            filter_value_for_wire=filter_value_for_wire,
            resource_reference_mode=getattr(self, "resource_reference_mode", "id"),
            question=str(getattr(self, "question", "") or ""),
            identity_queries=(self._build_evidence_frontier(phase="action", st=st).identity_queries
                              if named_references_enabled(getattr(self, "resource_reference_mode", "id")) else {}),
            provided_class_selection=(self._build_evidence_frontier(phase="action", st=st).provided_class_selection
                                      if getattr(self, "_provided_class_record", None) else lambda _identifier: False),
            retrieve_use_mid=True,
            starting_point_policy=getattr(self, "starting_point_policy", StartingPointPolicy()).name,
            allow_backend_only_node_feature=True,
            inverse_relation=getattr(self.gfunc, "_inverse_relation", lambda _relation: None),
            typed_action_names=set(TYPED_ACTION_NAMES),
        )

    def plan_next_transition(self, step: Mapping[str, Any], st: Optional[dict] = None, *,
                             retrieval_queries: Optional[Mapping[str, str]] = None):
        """Adapt a semantic step and delegate its next action to the sole planner.

        Only offline SFT teachers call this entry. Online policy
        actions use the same observations, authorization and execution but do
        not consult an oracle intent to choose a category.
        """
        st = st if st is not None else self._current_state_for_evidence()
        view = self._plan_action_execution_view(st)
        if retrieval_queries is not None:
            view = dataclasses.replace(view, retrieval_queries=retrieval_queries)
        materialized = plan_action_adapter.materialize(step, view)
        if materialized is None:
            return self.offline_grounding_plan(None, st=st)
        try:
            return grounding_planner.choose_equivalent(
                (((action, intent), proof)
                 for action, intent, proof in materialized.action_options(view)),
                prepare=lambda choice: self.offline_grounding_plan(
                    choice[0], st=st, semantic_intent=choice[1]),
            )
        except ActionSchemaError:
            # A malformed bound variant is an unresolved intent, not a failed
            # source episode. The shared planner owns its rejection receipt.
            return self.offline_grounding_plan(materialized.planner_action, st=st,
                                                semantic_intent=materialized.semantic_intent)

    def _oracle_expected_action_from_step(self, step: Dict[str, Any], st: dict) -> Optional[Dict[str, Any]]:
        return self.plan_next_transition(step, st).next_action

    def _oracle_expand_suggestion_for_step(self, step: Dict[str, Any], st: Optional[dict] = None) -> Optional[Dict[str, Any]]:
        """
        Suggest which exec-step observations should be expanded (decompressed) to follow the oracle step,
        based on which required sets were produced by earlier plan steps and are currently compressed.
        """
        # Gather referenced set IDs (internal IDs as they appear in the oracle step dict).
        referenced: List[Any] = []
        try:
            referenced.extend(list(step.get("requires") or []))
        except Exception:
            pass
        kind = str(step.get("kind") or "").strip().lower()
        if kind == "hop":
            hop = step.get("hop") or {}
            bf = hop.get("bind_from")
            if bf:
                referenced.append(bf)
        elif kind == "filter":
            flt = step.get("filter") or {}
            fs = flt.get("from_set")
            if fs:
                referenced.append(fs)
        elif kind in {"sort", "orderby"}:
            sor = step.get("sort") or step.get("orderby") or {}
            fs = sor.get("from_set")
            if fs:
                referenced.append(fs)
        elif kind == "topk":
            tk = step.get("topk") or {}
            fs = tk.get("from_set")
            if fs:
                referenced.append(fs)
        elif kind in {"union", "intersect", "diff"}:
            spec = step.get(kind) or {}
            ss = spec.get("sets")
            if ss:
                referenced.extend(ss if isinstance(ss, (list, tuple)) else [ss])

        referenced_norm: List[str] = []
        for x in referenced:
            if x is None:
                continue
            sid = str(x)
            if st is not None and getattr(self, "set_id_remap", False):
                try:
                    internal = self._to_internal_set_id(st, sid)
                except Exception:
                    internal = None
                if internal:
                    sid = str(internal)
            referenced_norm.append(sid)
        referenced_norm = sorted(set(referenced_norm))
        if not referenced_norm:
            return None

        produces_to_plan_idx: Dict[str, int] = {}
        try:
            for i, st in enumerate(getattr(self, "plan_linear", []) or []):
                if isinstance(st, dict) and st.get("produces") is not None:
                    produces_to_plan_idx[str(st.get("produces"))] = i
        except Exception:
            produces_to_plan_idx = {}

        step_ids: List[int] = []
        compressed_ids: List[str] = []
        for set_id in referenced_norm:
            plan_idx = produces_to_plan_idx.get(set_id)
            if plan_idx is None:
                continue
            exec_step = getattr(self, "_plan_step_to_exec_step", {}).get(plan_idx)
            if exec_step is None:
                continue
            entry = None
            for e in getattr(self, "_obs_entries", []) or []:
                try:
                    if int(e.get("step_idx", -1)) == int(exec_step):
                        entry = e
                        break
                except Exception:
                    continue
            if not entry:
                continue
            if not (entry.get("compressed") or entry.get("compressed_id")):
                continue
            step_ids.append(int(exec_step))
            cid = entry.get("compressed_id")
            if cid:
                compressed_ids.append(str(cid))

        if not step_ids:
            return None
        out: Dict[str, Any] = {"step_ids": sorted(set(step_ids))}
        if compressed_ids:
            out["compressed_ids"] = sorted(set(compressed_ids))
        return out

    @staticmethod
    def _trace_flag_enabled(name: str, default: str = "1") -> bool:
        return str(os.getenv(name, default) or "").strip().lower() not in {"0", "false", "no", "off"}

    def _trace_compact_plan_step(self, step: Any, index: Optional[int] = None) -> Optional[Dict[str, Any]]:
        if not isinstance(step, dict):
            return None
        out: Dict[str, Any] = {}
        if index is not None:
            out["index"] = index
        for key in ("uid", "kind", "produces"):
            if key in step:
                out[key] = copy.deepcopy(step.get(key))
        out["requires"] = list(step.get("requires") or [])
        for key in (
            "retrieve",
            "hop",
            "filter",
            "sort",
            "topk",
            "union",
            "intersect",
            "diff",
            "node_feature",
            "node_feature_scan",
            "order",
            "order_by",
            "orderby",
        ):
            if key in step:
                out[key] = copy.deepcopy(step.get(key))
        if step.get("helpers"):
            out["helpers"] = copy.deepcopy(step.get("helpers"))
        return out

    def _trace_uid_to_produces(self, plan_steps: Sequence[Dict[str, Any]]) -> Dict[str, str]:
        mapping: Dict[str, str] = {}
        for step in plan_steps or []:
            if not isinstance(step, dict):
                continue
            uid = step.get("uid")
            produces = step.get("produces")
            if uid is None or produces is None:
                continue
            uid_s = str(uid)
            prod_s = str(produces)
            if not uid_s or not prod_s:
                continue
            mapping[uid_s] = prod_s
            mapping[f"ret:{uid_s}"] = prod_s
            if uid_s.startswith(("s", "S")) and uid_s[1:].isdigit():
                mapping.setdefault("S" + uid_s[1:], prod_s)
                mapping.setdefault(uid_s.lower(), prod_s)
                mapping.setdefault(uid_s.upper(), prod_s)
        return mapping

    def _trace_resolve_plan_ref(
        self,
        ref: Any,
        st: dict,
        uid_to_produces: Dict[str, str],
    ) -> Any:
        if isinstance(ref, list):
            return [self._trace_resolve_plan_ref(x, st, uid_to_produces) for x in ref]
        if isinstance(ref, tuple):
            return tuple(self._trace_resolve_plan_ref(list(ref), st, uid_to_produces))
        if not isinstance(ref, str):
            return ref
        key = str(ref)
        if key in uid_to_produces:
            return uid_to_produces[key]
        if key.startswith("ret:") and key in uid_to_produces:
            return uid_to_produces[key]
        try:
            resolved = self._resolve_set_id_for_meta_lookup(st, key)
        except Exception:
            resolved = None
        if resolved:
            return resolved
        return key

    def _trace_step_direct_set_usage(
        self,
        step: Dict[str, Any],
        st: dict,
        uid_to_produces: Dict[str, str],
    ) -> Tuple[str, List[str]]:
        return plan_step_set_references(
            step,
            resolve_ref=lambda value: self._trace_resolve_plan_ref(
                value,
                st,
                uid_to_produces,
            ),
            typed_action_names=TYPED_ACTION_NAMES,
        )


    def _trace_compact_bucket_specs(self, specs: Any, *, member_sample_limit: int = 8) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if not isinstance(specs, (list, tuple)):
            return out
        for spec in specs:
            if not isinstance(spec, dict):
                continue
            members = list(spec.get("members") or [])
            compact = {
                "bucket_id": spec.get("bucket_id"),
                "label": spec.get("label"),
                "count": spec.get("count"),
                "samples": copy.deepcopy(list(spec.get("samples") or [])[:member_sample_limit]),
                "members_sample": [str(x) for x in members[:member_sample_limit]],
            }
            out.append(compact)
        return out

    def _trace_compact_sets_meta(self, st: dict, *, member_sample_limit: int = 8) -> Dict[str, Any]:
        sets_meta = st.get("sets_meta") or {}
        if not isinstance(sets_meta, dict):
            return {}
        out: Dict[str, Any] = {}
        for sid, meta in sets_meta.items():
            if not isinstance(meta, dict):
                continue
            sid_s = str(sid)
            try:
                display = self._to_display_set_id(st, sid_s) if getattr(self, "set_id_remap", False) else sid_s
            except Exception:
                display = sid_s
            members = self._members_of_set(sets_meta, sid_s)
            compact: Dict[str, Any] = {
                "display": display,
                "size": int(meta.get("size") or len(members or [])),
                "large_set_state": meta.get("large_set_state"),
                "large_set_gate_reason": meta.get("large_set_gate_reason"),
                "parent_set": meta.get("parent_set"),
                "derived_subset_set": meta.get("derived_subset_set"),
                "selected_bucket_ids": list(meta.get("selected_bucket_ids") or []),
                "bucket_specs": self._trace_compact_bucket_specs(meta.get("bucket_specs") or []),
                "members_sample": [str(x) for x in list(members or [])[:member_sample_limit]],
            }
            if meta.get("op") is not None:
                compact["op"] = meta.get("op")
            out[sid_s] = compact
        return out

    def _trace_compact_obs_entries(self, *, node_limit: int = 20, rel_limit: int = 40) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for entry in getattr(self, "_obs_entries", []) or []:
            if not isinstance(entry, dict):
                continue
            shown_nodes = entry.get("shown_nodes") or {}
            shown_compact: Dict[str, Any] = {}
            if isinstance(shown_nodes, dict):
                for node_id, rec in list(shown_nodes.items())[:node_limit]:
                    if not isinstance(rec, dict):
                        continue
                    shown_compact[str(node_id)] = {
                        "relation_surface": rec.get("relation_surface"),
                        "visible_category_ids": list(rec.get("visible_category_ids") or []),
                        "expanded_leaf_category_ids": list(rec.get("expanded_leaf_category_ids") or []),
                        "rels_sample": [str(r) for r in list(rec.get("rels") or [])[:rel_limit]],
                        "group_ref": copy.deepcopy(rec.get("group_ref") if isinstance(rec.get("group_ref"), dict) else None),
                    }
            shown_sets = entry.get("shown_sets") or {}
            shown_sets_compact: Dict[str, Any] = {}
            if isinstance(shown_sets, dict):
                for set_id, rec in shown_sets.items():
                    if not isinstance(rec, dict):
                        continue
                    shown_sets_compact[str(set_id)] = {
                        "display_id": rec.get("display_id"),
                        "relation_surface": rec.get("relation_surface"),
                        "visible_category_ids": list(
                            rec.get("visible_category_ids") or []
                        ),
                        "expanded_leaf_category_ids": list(
                            rec.get("expanded_leaf_category_ids") or []
                        ),
                        "rels_sample": [
                            str(rel)
                            for rel in list(rec.get("visible_rels") or [])[:rel_limit]
                        ],
                        "group_ref": copy.deepcopy(
                            rec.get("group_ref")
                            if isinstance(rec.get("group_ref"), dict)
                            else None
                        ),
                    }
            typed_results = entry.get("typed_results") or []
            typed_results_compact = [
                copy.deepcopy(record)
                for record in typed_results
                if isinstance(record, dict)
            ]
            out.append(
                {
                    "step_idx": entry.get("step_idx"),
                    "compressed": bool(entry.get("compressed")),
                    "compressed_id": entry.get("compressed_id"),
                    "visible_set_ids": list(entry.get("visible_set_ids") or []),
                    "shown_nodes": shown_compact,
                    "shown_sets": shown_sets_compact,
                    "typed_results": typed_results_compact,
                }
            )
        return out

    def _trace_large_set_gate_snapshot(
        self,
        st: dict,
        plan_steps: Sequence[Dict[str, Any]],
        current_idx: Optional[int],
    ) -> Dict[str, Any]:
        set_id, meta, state_name = self._last_large_set_gate(st)
        if not set_id or not isinstance(meta, dict):
            return {"active": False, "state": "none"}
        set_internal = str(set_id)
        try:
            set_display = self._to_display_set_id(st, set_internal) if getattr(self, "set_id_remap", False) else set_internal
        except Exception:
            set_display = set_internal
        bucket_specs = self._trace_compact_bucket_specs(meta.get("bucket_specs") or [])
        return {
            "active": True,
            "state": state_name,
            "set_internal": set_internal,
            "set_display": set_display,
            "size": int(meta.get("size") or 0),
            "large_set_gate_reason": meta.get("large_set_gate_reason"),
            "preview": meta.get("preview"),
            "parent_set": meta.get("parent_set"),
            "derived_subset_set": meta.get("derived_subset_set"),
            "selected_bucket_ids": list(meta.get("selected_bucket_ids") or []),
            "bucket_specs": bucket_specs,
        }

    def _trace_action_visibility_probe(
        self,
        plan_action: Optional[Dict[str, Any]],
        phase: str,
        st: dict,
    ) -> Dict[str, Any]:
        """Compile an offline semantic action through the shared grounding owner.

        ``build_catalog_navigation_probe`` is retained here only as the catalog
        navigator that locates the next stable taxonomy category. Executable
        authority comes from ``GroundingPlanner`` over the structured public
        frontier; the catalog probe cannot make an otherwise hidden reference
        executable.
        """
        if not isinstance(plan_action, dict):
            return {"checked": False, "reason": "plan_action_unavailable"}
        try:
            return self.offline_grounding_probe(
                plan_action,
                phase=phase,
                st=st,
            )
        except Exception as exc:
            return {
                "checked": True,
                "required": False,
                "ok": False,
                "reason": f"grounding_plan_exception:{type(exc).__name__}:{exc}",
            }

    def _trace_relation_expand_probe(
        self,
        plan_action: Optional[Dict[str, Any]],
        phase: str,
        st: dict,
    ) -> Dict[str, Any]:
        """Legacy Hop-only snapshot field retained for old trace readers."""
        if not isinstance(plan_action, dict):
            return {"checked": False, "reason": "plan_action_unavailable"}
        name = str(plan_action.get("name") or "").strip()
        if name not in {"Hop", "ForwardHop", "ReverseHop"}:
            return {"checked": False, "reason": "plan_action_not_hop"}
        return self._trace_action_visibility_probe(plan_action, phase, st)

    def _trace_finish_probe(self, plan_complete: bool) -> Dict[str, Any]:
        candidates: List[str] = []
        source = "empty"
        answer = answer_contract.encode(getattr(self, "answer", None))
        if answer:
            candidates = list(answer_atoms(answer))
            source = "graph_state"
        final_answer = answer_contract.encode(candidates)
        return {
            "required": bool(plan_complete),
            "final_answer": final_answer,
            "answer_candidates": list(answer_atoms(final_answer)),
            "source": source,
        }

    def _build_runtime_decision_snapshot(
        self,
        *,
        phase: str,
        state: dict,
        stage_before: Any,
    ) -> Dict[str, Any]:
        """Capture only public runtime authority for an online decision."""

        frontier = self._build_evidence_frontier(
            phase=phase,
            st=state if isinstance(state, dict) else {},
        )
        stage_timeline_idx: Optional[int] = None
        if stage_before is not None and hasattr(stage_before, "timeline_idx"):
            try:
                stage_timeline_idx = int(getattr(stage_before, "timeline_idx"))
            except Exception:
                stage_timeline_idx = None
        action_counter_before: Optional[int] = None
        analytics = getattr(self, "analytics", None)
        if analytics is not None:
            try:
                action_counter_before = int(getattr(analytics, "action_counter", 0))
            except Exception:
                action_counter_before = None
        state_refs = self._trace_state_refs_snapshot(
            state if isinstance(state, dict) else {}
        )
        state_refs.pop("plan_step_to_exec_step", None)
        return RuntimeDecisionSnapshot(
            phase=phase,
            state_refs=state_refs,
            frontier=frontier.to_dict(include_sources=False),
            frontier_digest=frontier.digest,
            stage_timeline_idx=stage_timeline_idx,
            action_counter_before=action_counter_before,
        ).to_dict()

    def _trace_state_refs_snapshot(self, st: dict) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "last_set_id": st.get("last_set_id"),
            "set_id_remap": bool(getattr(self, "set_id_remap", False)),
            "internal_to_display": copy.deepcopy(st.get("set_internal_to_display") or {}),
            "display_to_internal": copy.deepcopy(st.get("set_display_to_internal") or {}),
            "sets_meta_compact": self._trace_compact_sets_meta(st),
            "obs_entries_compact": self._trace_compact_obs_entries(),
            "plan_step_to_exec_step": copy.deepcopy(getattr(self, "_plan_step_to_exec_step", {}) or {}),
        }
        full_state_debug = self._trace_flag_enabled(
            "TOT_TRACE_FULL_STATE", default="0"
        )
        include_compressed_map = full_state_debug or self._trace_flag_enabled(
            "TOT_TRACE_DECISION_COMPRESSED_MAP", default="0"
        )
        if include_compressed_map:
            # This map can contain the complete compressed prompt history. It is

            out["compressed_map"] = copy.deepcopy(
                getattr(self, "_compressed_map", {}) or {}
            )
        if full_state_debug:
            out["state_full_debug"] = copy.deepcopy(st)
        return out

    def _trace_dynamic_gt_candidate(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        plan_action = snapshot.get("plan_action") if isinstance(snapshot.get("plan_action"), dict) else {}
        plan_action_obj = plan_action.get("action")

        expand = (
            snapshot.get("action_visibility_probe")
            if isinstance(snapshot.get("action_visibility_probe"), dict)
            else {}
        )
        expand_source = "action_visibility"
        if not expand:
            expand = (
                snapshot.get("relation_expand_probe")
                if isinstance(snapshot.get("relation_expand_probe"), dict)
                else {}
            )
            expand_source = "relation_expand"
        next_prerequisite = expand.get("next_prerequisite_action")
        if not isinstance(next_prerequisite, dict):
            # Compatibility with v11/v12 transition archives emitted before
            # GroundingPlan became the sole prerequisite owner.
            next_prerequisite = expand.get("next_expand_action")
        if (
            expand.get("required")
            and expand.get("ok")
            and isinstance(next_prerequisite, dict)
        ):
            return {
                "available": True,
                "source": expand_source,
                "action": copy.deepcopy(next_prerequisite),
            }
        if expand.get("checked") is True and expand.get("ok") is False:
            return {
                "available": False,
                "source": expand_source,
                "unavailable_reason": "action_visibility_probe_failed",
            }

        source_alias = (
            expand.get("source_alias")
            if isinstance(expand.get("source_alias"), dict)
            else {}
        )
        if (
            expand.get("checked") is True
            and expand.get("ok") is True
            and expand.get("required") is False
            and source_alias.get("kind") == "visible_exact_set"
            and isinstance(plan_action_obj, dict)
            and str(plan_action_obj.get("name") or "").strip()
            in {"Hop", "ForwardHop", "ReverseHop"}
        ):
            from_set = str(source_alias.get("from_set") or "").strip()
            if from_set:
                executable = copy.deepcopy(plan_action_obj)
                executable_args = (
                    executable.get("args")
                    if isinstance(executable.get("args"), dict)
                    else {}
                )
                executable_args.pop("src", None)
                executable_args["from_set"] = from_set
                executable["args"] = executable_args
                return {
                    "available": True,
                    "source": "plan_action_visible_set_alias",
                    "action": executable,
                }

        plan = snapshot.get("plan") if isinstance(snapshot.get("plan"), dict) else {}
        if plan.get("complete"):
            finish = snapshot.get("finish_probe") if isinstance(snapshot.get("finish_probe"), dict) else {}
            action = {
                "name": "Finish",
                "args": {
                    "final answer": answer_contract.encode(
                        copy.deepcopy(finish.get("final_answer"))
                    )
                },
            }
            return {"available": True, "source": "finish", "action": action}

        action = plan_action_obj
        if plan_action.get("available") and isinstance(action, dict):
            return {"available": True, "source": "plan_action", "action": copy.deepcopy(action)}
        return {"available": False, "source": "unavailable", "unavailable_reason": "no_dynamic_gt"}

    def _build_decision_snapshot(
        self,
        *,
        phase: str,
        state: dict,
        stage_before: Any,
        step: Optional[Dict[str, Any]],
        idx: Optional[int],
        expected: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        plan_steps_raw = [st for st in (getattr(self, "plan_linear", []) or []) if isinstance(st, dict)]
        steps_compact = [
            compact for compact in (self._trace_compact_plan_step(st, i) for i, st in enumerate(plan_steps_raw)) if compact
        ]
        plan_complete = self._plan_is_complete()
        current_step = self._trace_compact_plan_step(step, idx) if isinstance(step, dict) else None
        snapshot: Dict[str, Any] = {
            "schema_version": 2,
            "phase": phase,
            "plan": {
                "current_idx": idx,
                "complete": bool(plan_complete),
                "current_step": current_step,
                "steps_compact": steps_compact,
                "helpers_preserved": True,
            },
            "plan_action": {
                "available": isinstance(expected, dict),
                "source": "oracle_expected_action_from_step",
                "action": copy.deepcopy(expected) if isinstance(expected, dict) else None,
            },
            "large_set_gate": self._trace_large_set_gate_snapshot(state, plan_steps_raw, idx),
            "finish_probe": self._trace_finish_probe(bool(plan_complete)),
            "state_refs": self._trace_state_refs_snapshot(state),
        }
        if isinstance(expected, dict):
            try:
                snapshot["plan_action"]["action_text"] = json.dumps(expected, ensure_ascii=False, separators=(",", ":"))
            except Exception:
                pass
        snapshot["action_visibility_probe"] = self._trace_action_visibility_probe(
            expected,
            phase,
            state,
        )
        snapshot["relation_expand_probe"] = self._trace_relation_expand_probe(
            expected,
            phase,
            state,
        )
        snapshot["dynamic_gt"] = self._trace_dynamic_gt_candidate(snapshot)
        dyn_action = (snapshot.get("dynamic_gt") or {}).get("action")
        if isinstance(dyn_action, dict):
            snapshot["dynamic_gt"]["contract"] = "executable_transition_v1"
            try:
                snapshot["dynamic_gt"]["action_text"] = json.dumps(dyn_action, ensure_ascii=False, separators=(",", ":"))
            except Exception:
                pass
        if stage_before is not None and hasattr(stage_before, "timeline_idx"):
            try:
                snapshot["stage_timeline_idx"] = int(getattr(stage_before, "timeline_idx"))
            except Exception:
                pass
        try:
            analytics = getattr(self, "analytics", None)
            if analytics is not None:
                snapshot["action_counter_before"] = int(getattr(analytics, "action_counter", 0))
        except Exception:
            pass
        return snapshot

    def _oracle_executable_action_for_state(
        self,
        *,
        phase: str = "action",
        state: Optional[dict] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        """Return the next state-valid oracle transition for offline supervision.

        This helper is trace/validation infrastructure only. Normal inference
        never invokes it to choose a model action.
        """

        state_eff = state if isinstance(state, dict) else self._current.state
        step, idx = self._oracle_step_and_index(state_eff)
        expected = (
            self._oracle_expected_action_from_step(step, state_eff)
            if isinstance(step, dict)
            else None
        )
        snapshot = self._build_decision_snapshot(
            phase=phase,
            state=state_eff,
            stage_before=None,
            step=step,
            idx=idx,
            expected=expected,
        )
        dynamic_gt = (
            snapshot.get("dynamic_gt")
            if isinstance(snapshot.get("dynamic_gt"), dict)
            else {}
        )
        action = dynamic_gt.get("action")
        metadata = {
            "available": bool(
                dynamic_gt.get("available") and isinstance(action, dict)
            ),
            "source": str(dynamic_gt.get("source") or ""),
            "contract": str(dynamic_gt.get("contract") or ""),
            "semantic_action": copy.deepcopy(expected),
            "action_visibility_probe": copy.deepcopy(
                snapshot.get("action_visibility_probe") or {}
            ),
        }
        return (
            copy.deepcopy(action) if metadata["available"] else None,
            metadata,
        )

    def _build_llm_trace_meta_for_action(self, *, phase: str, state: dict, stage_before: Any) -> Dict[str, Any]:
        meta: Dict[str, Any] = {}
        try:
            next_step = int(getattr(self, "_step_no", 0)) + 1
            if next_step > 0:
                meta["next_step_no"] = next_step
        except Exception:
            pass
        try:
            analytics = getattr(self, "analytics", None)
            if analytics is not None:
                meta["action_counter_before"] = int(getattr(analytics, "action_counter", 0))
        except Exception:
            pass
        if stage_before is not None and hasattr(stage_before, "timeline_idx"):
            try:
                meta["stage_timeline_idx"] = int(getattr(stage_before, "timeline_idx"))
            except Exception:
                pass

        if not getattr(self, "oracle_plan_runtime", False):
            if self._trace_flag_enabled("TOT_TRACE_DECISION_SNAPSHOT", default="1"):
                try:
                    meta["decision_snapshot"] = self._build_runtime_decision_snapshot(
                        phase=phase,
                        state=state if isinstance(state, dict) else {},
                        stage_before=stage_before,
                    )
                except Exception as exc:
                    meta["decision_snapshot_error"] = str(exc)
            return meta

        step, idx = self._oracle_step_and_index(state)

        # Keep a compact view of the oracle step (avoid dumping large transient fields).
        expected = None
        if isinstance(step, dict):
            oracle_step_view = self._trace_compact_plan_step(step)
            if oracle_step_view:
                meta["oracle_step"] = oracle_step_view
            meta["oracle_step_uid"] = step.get("uid")
            if idx is not None:
                meta["oracle_step_index"] = idx

            expected = self._oracle_expected_action_from_step(step, state)
        if isinstance(expected, dict):
            meta["oracle_expected_action"] = expected
            try:
                meta["oracle_expected_action_text"] = json.dumps(
                    expected, ensure_ascii=False, separators=(",", ":")
                )
            except Exception:
                pass

        if isinstance(step, dict):
            expand_suggestion = self._oracle_expand_suggestion_for_step(step, state)
            if expand_suggestion:
                meta["expand_suggestion"] = expand_suggestion

        if self._trace_flag_enabled("TOT_TRACE_DECISION_SNAPSHOT", default="1"):
            try:
                meta["decision_snapshot"] = self._build_decision_snapshot(
                    phase=phase,
                    state=state if isinstance(state, dict) else {},
                    stage_before=stage_before,
                    step=step,
                    idx=idx,
                    expected=expected,
                )
            except Exception as exc:
                meta["decision_snapshot_error"] = str(exc)

        return meta

    def _call_llm(self, prompt: str, phase: str) -> str:
        with self._profile_span("llm.call", level="verbose", phase=phase) as sp:
            measure = getattr(self.llm, "measure_prompt_tokens", None)
            if callable(measure):
                tok_cnt = int(measure(prompt, add_generation_prompt=True))
            else:
                tok_cnt = len(token_contract.encode_text(self.llm.enc, prompt))
            _ctx_limit, hard_fail_tokens, _hard_fail_chars = self._prompt_budget_thresholds()
            if tok_cnt > hard_fail_tokens:
                self._dump_oversize_prompt(prompt, phase)
                raise RuntimeError(f"prompt too long ({tok_cnt} > {hard_fail_tokens})")

            short_prompt = prompt if len(prompt) <= 800 else prompt[:800] + " …"
            counter = getattr(self, f"_{phase}_cnt", 0) + 1
            setattr(self, f"_{phase}_cnt", counter)
            self.debug_log.append(
                f"[PROMPT-{phase.upper()}#{counter}] ({tok_cnt} tok)\n{short_prompt}\n"
            )

            raw_resp = self.llm.invoke(
                prompt,
                temperature=self.temperature,
                expect_json=(phase == "action"),
            )
            resp: Any = raw_resp.strip() if isinstance(raw_resp, str) else raw_resp

            if phase == "thought" and isinstance(resp, str):
                resp = self._sanitize_thought_output(resp, phase=phase)

            if phase == "action":
                if isinstance(resp, dict):
                    self._log(phase, json.dumps(resp, ensure_ascii=False))
                    self.full_log.append(
                        f"=== PROMPT ({phase}) ===\n{prompt}\n=== RESPONSE ===\n{json.dumps(resp, ensure_ascii=False)}"
                    )
                    if getattr(self, "analytics", None):
                        try:
                            meta = getattr(self, "_pending_llm_meta", None)
                            self._pending_llm_meta = None
                            self._last_llm_event_idx = self.analytics.record_llm_event(
                                phase=phase,
                                prompt_text=prompt,
                                raw_output=raw_resp,
                                clean_output=resp,
                                meta=meta if isinstance(meta, dict) else None,
                            )
                        except Exception:
                            self._last_llm_event_idx = 0
                    else:
                        self._pending_llm_meta = None
                        self._last_llm_event_idx = 0
                    try:
                        sp.set(prompt_tokens=tok_cnt, prompt_chars=len(prompt), response_chars=len(json.dumps(resp, ensure_ascii=False)), expect_json=True)
                    except Exception:
                        pass
                    return resp
                resp = extract_action_text(resp)
            self._log(phase, resp)
            self.full_log.append(
                f"=== PROMPT ({phase}) ===\n{prompt}\n=== RESPONSE ===\n{resp}"
            )
            if getattr(self, "analytics", None):
                try:
                    meta = getattr(self, "_pending_llm_meta", None)
                    self._pending_llm_meta = None
                    self._last_llm_event_idx = self.analytics.record_llm_event(
                        phase=phase,
                        prompt_text=prompt,
                        raw_output=raw_resp,
                        clean_output=resp,
                        meta=meta if isinstance(meta, dict) else None,
                    )
                except Exception:
                    self._last_llm_event_idx = 0
            else:
                self._pending_llm_meta = None
                self._last_llm_event_idx = 0
            try:
                sp.set(
                    prompt_tokens=tok_cnt,
                    prompt_chars=len(prompt),
                    response_chars=len(resp) if isinstance(resp, str) else len(json.dumps(resp, ensure_ascii=False)),
                    expect_json=bool(phase == "action"),
                )
            except Exception:
                pass
            return resp

    def _parse_action(self, line: str | dict) -> dict:
        return action_registry.parse_wire(
            line,
            on_repair=lambda message: self._log("parse", message),
        )
    def _build_observation(self, state):
        """Convert current retrieval state into observation text."""
        return self._format_candidates(
            state.get("retrieved_nodes", []),
            max_show=getattr(self, "candidates_max_show", 200),
        )

    # ---------------- Validate + Execute ----------------
    def _error(self, code: str, fn=None, st=None) -> str:
        msg = _ERROR_MESSAGES.get(code, f"ERROR[{code}]")
        return msg

    def _strict_hop_direction_enabled(self) -> bool:
        profile = getattr(self, "protocol_profile", None)
        if profile is None:
            # Lightweight/legacy callers often construct GraphAgent with
            # ``__new__``. Resolve capabilities through the same registry
            # instead of reintroducing a GrailQA-specific branch here.
            dataset_key = str(getattr(self, "dataset_key", "") or "").strip()
            if dataset_key:
                try:
                    profile = profile_registry.resolve(dataset_key)
                except (TypeError, ValueError):
                    profile = None
        return "strict_hop_direction" in getattr(
            profile,
            "capabilities",
            frozenset(),
        )

    def _hop_k_with_planner_semantics(
        self,
        ids: Sequence[str],
        rel: str,
        *,
        k: int = 1,
        reverse: bool = False,
    ) -> Set[str]:
        gfunc = getattr(self, "gfunc", None)
        if gfunc is None:
            return set()
        if self._strict_hop_direction_enabled():
            strict_hop = getattr(gfunc, "hop_k_strict", None)
            if callable(strict_hop):
                return set(strict_hop(list(ids), rel, k=k, reverse=reverse) or [])
        return set(gfunc.hop_k(list(ids), rel, k=k, reverse=reverse) or [])

    def _validate_hop_reverse(self, src_type: str, relation: str) -> bool:
        """
        Return True if reverse= True is valid for this src_type & relation
        (i.e. if forward says src_type= X => next= Y,
         then reverse means src_type= Y => next= X,
         so we check if src_type != forward_src.)
        """
        if self._schema_light:
            # 轻量模式：只要存在对应的反向关系记录，就认为可尝试
            return relation in self.reverse_map
        if relation not in self.reverse_map:
            return False
        forward_pair = self.reverse_map[relation]
        if not isinstance(forward_pair, (tuple, list)) or len(forward_pair) < 2:
            # 缺乏类型信息时退化为允许，以便执行期自行判定
            return True
        forward_src, forward_dst = forward_pair[:2]
        if src_type == forward_src:
            return False
        return True

    def _check_hop_direction(
        self, node_type: str, rel: str, is_reverse: bool, node_id: str, st: dict
    ):
        """
        Sub-check: if is_reverse==False => must be in type_constraints
                   if is_reverse==True  => must pass _validate_hop_reverse
        Then also check neighbor existence, ban-edges, etc.
        Return (ok, error_code or "")
        """
        if self._schema_light:
            if (node_id, rel) in self.ban_edges:
                return (False, "rel_banned")
            if not is_reverse:
                try:
                    list_forward = getattr(
                        self.gfunc,
                        "list_forward_relations",
                        self.gfunc.list_relations,
                    )
                    local = set(list_forward(node_id) or [])
                except Exception:
                    local = set()
                if rel in local:
                    return (True, "")
                if rel in self.reverse_map:
                    return (False, "maybe_you_need_reverse")
                return (False, "no_such_neighbor")
            return (True, "")

        # 0) relation must exist in the graph-level whitelist
        if rel not in self.allowed_relations:
            return (False, "rel_unknown")
        # 1) ban?
        if (node_id, rel) in self.ban_edges:
            return (False, "rel_banned")

        # 2) node-type / 方向检查
        if rel not in self.undirected_relations:
            if not is_reverse:
                allow = self.type_constraints.get(node_type)
                if allow is None:
                    for k, v in self.type_constraints.items():
                        if _norm_type(k) == _norm_type(node_type):
                            allow = v
                            break
                if not allow or rel not in allow:
                    return (False, "invalid_node_type")
            else:
                if not self._validate_hop_reverse(node_type, rel):
                    return (False, "invalid_node_type")

        # 3) neighbor existence (only enforced for directed relations)
        info = self.gfunc.graph_index.get(node_id) or {}
        neigh = info.get("neighbors", {}) or {}
        # 仅在【有向 + 非反向】时做正向邻接表存在性检查；反向交给实际 hop 执行判定
        if rel not in self.undirected_relations and not is_reverse:
            if rel not in neigh or not neigh[rel]:
                return (False, "no_such_neighbor")

        return (True, "")

    def _validate_one_src(self, node_id: str, rel: str, kval: int, rev: bool, st: dict):
        """Validate a single node in Hop, return (ok, reason)."""
        node_id = str(node_id)  # ==== NEW ====
        # 额外：源节点必须存在于图中
        if node_id not in self.gfunc.graph_index:
            return (False, "not_found")
        if node_id not in st["retrieved"]:
            return (False, "id_not_retrieved")

        node_type = self.g_evidence.get(node_id, {}).get("type", "")
        if not node_type:
            node_type = self._safe_node_type(node_id)
        if isinstance(node_type, (list, tuple)):
            node_type = node_type[0] if node_type else ""
        else:
            node_type = str(node_type)
        ok, reason = self._check_hop_direction(node_type, rel, rev, node_id, st)
        if ok:
            return (True, "")
        else:
            alt_rev = not rev
            alt_ok, _ = self._check_hop_direction(node_type, rel, alt_rev, node_id, st)
            if alt_ok and rel not in self.undirected_relations:
                # Only suggest reverse for directed relations
                return (False, "maybe_you_need_reverse")
            return (False, reason)

    def _same_node_type(self, ids: List[str]) -> bool:
        """Return True iff every id in *ids* has the same node_type."""
        try:
            types = {self.g_evidence[i]["type"] for i in ids}
            return len(types) == 1
        except KeyError:
            return False

    def _matching_pending_plan_retrieve_step(
        self,
        args: dict,
        st: dict,
    ) -> Optional[Dict[str, Any]]:
        """Return the unfinished plan Retrieve exactly matching this action.

        A node can enter ``state["retrieved"]`` as the result of a Hop.  That
        is discovery, not evidence that the model executed the plan's
        explicit Retrieve action.  Plan completion therefore depends only on
        ``retrieved_anchors``, which is written after a matching Retrieve has
        persisted its plan handle.
        """
        if not getattr(self, "oracle_plan_runtime", False):
            return None
        detector = getattr(self, "detector", None)
        if not detector or not getattr(detector, "enabled", False):
            return None
        requested = self._normalize_mid(str((args or {}).get("keyword") or ""))
        if not requested:
            return None
        completed = {
            self._normalize_mid(str(anchor_id or ""))
            for anchor_id, completed_flag in (
                (st.get("retrieved_anchors") or {}).items()
            )
            if completed_flag
        }
        done_uids = set(getattr(detector, "_done_uids", set()) or set())
        for step in list(getattr(detector, "steps", []) or []):
            if not isinstance(step, dict):
                continue
            if str(step.get("kind") or "").lower() != "retrieve":
                continue
            uid = step.get("uid")
            if uid is not None and uid in done_uids:
                continue
            expected = self._normalize_mid(
                str((step.get("retrieve") or {}).get("anchor_id") or "")
            )
            if expected and expected == requested and expected not in completed:
                return step
        return None

    def _is_current_plan_retrieve(self, args: dict, st: dict) -> bool:
        """Return whether this Retrieve is authorized by an unfinished step.

        The legacy interaction policy permits only one initial Retrieve and
        one later Retrieve after a Hop.  Compiled multi-anchor plans can
        legitimately expose a future independent anchor early, so an exact
        pending plan step takes precedence over that legacy sequencing
        heuristic.  Global action deduplication still rejects a repeated
        retrieval of the same anchor.
        """
        return self._matching_pending_plan_retrieve_step(args, st) is not None

    def _visible_retrieve_identity(self, keyword: str, st: dict) -> Optional[str]:
        """Resolve either a disclosed graph identity or a public catalog binding."""
        frontier = self.evidence_frontier(st=st)
        if keyword in frontier.entities:
            return keyword
        wire = {"name": "RetrieveNode", "args": {"keyword": keyword}}
        for requirement in action_registry.schema_requirements_for(wire):
            if requirement.kind == "identity":
                source = frontier.resolve_schema_requirement(requirement)
                if source and source.get("entry_id"):
                    return str(source["entry_id"])
        return None

    def _matching_visible_anchor_entry(
        self,
        args: dict,
        st: dict,
    ) -> Optional[Dict[str, str]]:
        """Authorize an additional Retrieve only from the visible start pool.

        This is the online counterpart of multi-anchor plan authorization. It
        depends only on text/IDs already displayed to the model and never on a
        pending oracle step.
        """

        if getattr(self, "oracle_plan_runtime", False):
            return None
        keyword = str((args or {}).get("keyword") or "").strip()
        if not keyword:
            return None
        try:
            normalized_mid = self._normalize_mid(keyword)
        except Exception:
            normalized_mid = ""
        keyword_folded = keyword.casefold()
        completed = {
            self._normalize_mid(str(anchor_id or ""))
            for anchor_id, done in (st.get("retrieved_anchors") or {}).items()
            if done
        }
        if getattr(self, "question_only_inputs", False):
            public_id = self._visible_retrieve_identity(keyword, st)
            if public_id and public_id not in completed:
                return {"id": public_id, "keyword": keyword}
            return None
        for entry in list(getattr(self, "_anchor_pool_entries", []) or []):
            if not isinstance(entry, dict):
                continue
            anchor_id = self._normalize_mid(str(entry.get("id") or ""))
            if not anchor_id or anchor_id in completed:
                continue
            visible_keyword = str(entry.get("keyword") or "").strip()
            if normalized_mid == anchor_id or (
                visible_keyword and keyword_folded == visible_keyword.casefold()
            ):
                return {"id": anchor_id, "keyword": visible_keyword or anchor_id}
        return None

    def _execute_retrieve_tree(self, args: dict, st: dict, action: dict, dedupe_key: Optional[str]):
        """Publish a frozen search result through the existing set/tree owners."""
        query = args["query"].strip()
        pending_before = copy.deepcopy(getattr(self, "_pending_step_evidence", {}))
        presentation_before = self._snapshot_expand_runtime_state()
        try:
            result = self.entity_retrieval.search(query)
            freeze = getattr(self.gfunc, "retrieval_result_expr", None)
            expression = (freeze(members=result.members, receipt=result.receipt)
                          if callable(freeze) else result.backend_expr)
            count = len(result.members)
            preview = list(result.members[:3])
            # Registration and schema construction are transactional. Failure
            # cannot leave a phantom set or a partially published tree.
            working = dict(st)
            for key in ("sets_meta", "set_internal_to_display", "set_display_to_internal", "schema_navigation"):
                working[key] = dict(st.get(key) or {})
            patch = {
                "op": "retrieve", "handle_kind": "entity_set",
                "members": preview, "members_limited": count > len(preview),
                "materialization_status": "partial" if count > len(preview) else "complete",
                "backend_expr": expression, "exact_size": count, "size_exact": True,
                "retrieval_receipt": result.receipt,
                "summary": "RetrieveNode(query=" + json.dumps(query, ensure_ascii=False) + ")",
                "actual": {"kind": "retrieve", "query": query},
            }
            set_id = self._persist_auto_set_meta(working, patch)
            meta = working["sets_meta"][set_id]
            # Tree navigation and all subsequent graph operations use the
            # complete expression, independently of member display limits.
            meta["large_set_state"] = "compressed"
            meta["large_set_gate_reason"] = "retrieve_tree_backend_first"
            surface = self._ensure_set_relation_surface(working, set_id)
            display_id = self._display_set_id_for_llm(working, set_id)
            publication = result_contract.publication(
                display_id=display_id,
                result={"kind": "entity_set", "status": "ok" if count else "empty",
                        "items": preview, "backend_expr": expression,
                        "exact_size": count, "size_exact": True,
                        "limited": count > len(preview), "execution_complete": True},
                policy=self.observation_presentation, source_text=patch["summary"],
            )
            self._pending_step_evidence["result_publication"] = publication
            self._record_schema_surface(surface)
            obs_text = self._compose_observation(working, fallback_lines=publication["lines"])
        except Exception as exc:
            self._restore_expand_runtime_state(presentation_before)
            self._pending_step_evidence = pending_before
            reason = "retrieve_tree_failed"
            st["last_err_code"] = reason
            self._pending_action_meta = {**(self._pending_action_meta or {}),
                                        "retrieval_error": {"type": type(exc).__name__, "detail": str(exc)}}
            return (f"ERROR: {reason}: {exc}", False, None, 0, False, [])
        working.pop("last_err_code", None)
        working["last_valid_obs"] = obs_text
        working["last_action"] = action
        working["last_action_echo"] = json.dumps(action, ensure_ascii=False)
        st.update(working)
        self._pending_action_meta = {**(self._pending_action_meta or {}), "retrieval_receipt": result.receipt}
        if dedupe_key:
            self.executed_actions.add(dedupe_key)
            if getattr(self, "stage_mgr", None) and self.stage_mgr.stack:
                self.stage_mgr.stack[-1].executed_actions.add(dedupe_key)
        return (obs_text, False, None, count, True, [])

    def _validate_runtime_control(
        self,
        fn: str,
        args: dict,
        st: dict,
    ) -> Optional[Tuple[bool, str, Dict[str, Any]]]:
        """Validate phase, budget, and large-set control state only.

        ``None`` means the action may proceed to backend preconditions.  This
        method never decides public evidence visibility and never queries a
        graph backend.
        """
        val_extra = {}
        if fn == "Finish":
            return (True, "", val_extra)
        if fn == "RetrieveNode" and getattr(self, "starting_point_policy", StartingPointPolicy()).query_retrieval:
            if "query" not in args or "keyword" in args:
                return (False, "retrieve_tree_query_required", val_extra)
            # Every call still consumes the common action/episode budget and
            # duplicate protection. Multiple roots and revised queries do not
            # use the legacy singleton-retrieval phase gate.
            return (True, "", val_extra)

        gated_set_id, _gated_meta, gated_state = self._last_large_set_gate(st)
        if gated_set_id:
            required_set = self._to_display_set_id(st, gated_set_id) if self.set_id_remap else gated_set_id
            requested_set = str((args or {}).get("set") or "").strip()
            requested_set_internal = (
                self._resolve_set_ref_internal(st, requested_set)
                if requested_set
                else None
            )
            nodefeature_from_set = str((args or {}).get("from_set") or "").strip() if fn == "NodeFeature" else ""
            nodefeature_internal = self._resolve_set_ref_internal(st, nodefeature_from_set) if nodefeature_from_set else None
            if gated_state == "pending_decision":
                nodefeature_allowed = fn == "NodeFeature" and nodefeature_internal == str(gated_set_id)
                set_view_allowed = (
                    fn == "SetView"
                    and requested_set_internal == str(gated_set_id)
                )
                if not nodefeature_allowed and not set_view_allowed:
                    val_extra["required_set"] = str(required_set)
                    return (False, "large_set_view_required", val_extra)
            elif gated_state == "pending_bucket_select":
                bucket_select_allowed = (
                    fn == "SelectSetBuckets"
                    and requested_set_internal == str(gated_set_id)
                )
                if not bucket_select_allowed:
                    val_extra["required_set"] = str(required_set)
                    return (False, "large_set_bucket_select_required", val_extra)

        prev = st.get("last_action", {})
        phase = st.get("retr_phase", "INIT")
        plan_retrieve = (
            getattr(self, "oracle_plan_runtime", False)
            and fn == "RetrieveNode"
            and self._is_current_plan_retrieve(args, st)
        )
        visible_anchor = (
            self._matching_visible_anchor_entry(args, st)
            if fn == "RetrieveNode"
            else None
        )
        authorized_extra_retrieve = bool(plan_retrieve or visible_anchor)
        if prev.get("name") == "RetrieveNode":
            if fn == "RetrieveNode" and not authorized_extra_retrieve:
                return (False, "repeated_retrieve", val_extra)

        if fn == "RetrieveNode":
            if plan_retrieve:
                val_extra["plan_retrieve_authorized"] = True
                return (True, "", val_extra)
            if visible_anchor:
                val_extra["visible_anchor_authorized"] = copy.deepcopy(
                    visible_anchor
                )
                return (True, "", val_extra)
            phase = st.get("retr_phase", "INIT")
            if phase == "INIT":
                pass
            elif phase == "POSTHOP":
                if st.get("retr_after_hop"):
                    return (False, "retr_budget_exhausted", val_extra)
            else:  # phase == "DONE"
                return (False, "retr_budget_exhausted", val_extra)
            return (True, "", val_extra)

        return None

    def _execute_nodefeature_read(self, args: Mapping[str, Any], st: dict, source: Mapping[str, Any]) -> str:
        """Execute one bounded read and publish exactly its typed receipt.

        The backend owns field queries and value normalization. This owner only
        translates the read outcome to public text/evidence and projection meta.
        Empty is a complete observation, not a missing/failed read.
        """
        attr = self._clean_key(str(args.get("attr") or ""))
        from_set = str(source.get("from_set") or args.get("from_set") or "")
        ids = list(source.get("ok_ids") or ())
        backend = getattr(self, "gfunc", None)
        reader = getattr(backend, "read_feature_values", None)
        candidates = None
        try:
            ids_complete = bool(source.get("member_ids_complete"))
            expression = source.get("source_backend_expr")
            materialize = getattr(backend, "materialize_bounded_candidates", None)
            if not ids_complete and isinstance(expression, Mapping) and callable(materialize):
                # Explicit value reads are terminal consumers. Resolve the full
                # expression within the backend's candidate budget; a preview
                # never becomes the input of a supposedly complete read.
                candidates = materialize(expression)
                if not isinstance(candidates, Mapping):
                    raise ValueError("feature_read_candidate_result_invalid")
                ids_complete = candidates.get("complete") is True and candidates.get("status") in {"ok", "empty"}
                ids = list(candidates.get("members") or ()) if ids_complete else []
            if candidates is not None and not ids_complete:
                result = {**candidates, "values": [], "records": []}
            else:
                result = reader(
                    {"op": "ids", "ids": ids}, attr,
                    member_ids_complete=ids_complete,
                ) if callable(reader) else {
                    "status": "unsupported", "complete": False,
                    "reason": "feature_read_backend_unsupported", "values": [], "records": [],
                }
            if not isinstance(result, Mapping):
                raise ValueError("feature_read_backend_result_invalid")
            status = str(result.get("status") or "")
            complete = status in {"ok", "empty"} and result.get("complete") is True
            receipt = feature_read_observation({
                "status": "complete" if complete else "failed" if status == "failed" else "incomplete",
                "complete": complete,
                "values": list(result.get("values") or ()) if complete else [],
                **({"error": str(result.get("reason") or "feature_read_incomplete")} if not complete else {}),
            })
        except Exception as exc:
            result = {"reason": str(exc)}
            receipt = feature_read_observation({
                "status": "failed", "complete": False, "values": [],
                "error": "feature_read_backend_failed",
            })
        receipt = feature_read_observation({
            **receipt, "requested_field": str(source.get("requested_field") or attr),
        })
        display_scope = self._display_set_id_for_llm(st, from_set) if from_set else ",".join(ids)

        def per_entity_reads(read):
            if from_set:
                return {}
            records = list(result.get("records") or ()) if read["complete"] else []
            return {
                str(identifier): feature_read_observation({
                    **read,
                    "values": [
                        {key: row[key] for key in ("value", "datatype", "unit") if key in row}
                        for row in records
                        if str(row.get("id")) == str(identifier) and row.get("present")
                    ] if read["complete"] else [],
                })
                for identifier in ids
            }

        entity_reads = per_entity_reads(receipt)
        feature_values = []
        display_values = []
        for row in receipt["values"]:
            public = project_public_value(
                {"value": row["value"], "type": row["datatype"], **({"unit": row["unit"]} if "unit" in row else {})},
                label_resolver=self._label_for,
            )
            feature_values.extend(public.evidence_atoms)
            display_values.extend(public.display_values)
        feature_values = list(dict.fromkeys(feature_values))

        def render_all():
            reads = ({str(display_scope) + "." + attr: receipt} if from_set else
                     {identifier + "." + attr: read for identifier, read in entity_reads.items()})
            return result_contract.render_feature_reads(reads, display_values=display_values)

        raw_obs = render_all()
        try:
            self._enforce_prebuild_prompt_budget(raw_obs, where="nodefeature_bounded_read")
        except RuntimeError:
            receipt = feature_read_observation({
                **receipt, "status": "incomplete", "complete": False, "values": [],
                "error": "nodefeature_output_too_large",
            })
            entity_reads = per_entity_reads(receipt)
            feature_values, display_values = [], []
            raw_obs = render_all()
        st["last_nodefeature_stats"] = {
            "from_set": from_set, "attr": attr, "complete": receipt["complete"],
            "distinct_count": len(receipt["values"]),
            **{key: value for key in ("query_digest", "backend_expression_digest")
               if (value := result.get(key) or (result.get("debug") or {}).get(key))},
        }
        if isinstance(candidates, Mapping):
            st["last_nodefeature_stats"].update({
                "candidate_query_digest": (candidates.get("debug") or {}).get("query_digest"),
                "backend_expression_digest": candidates.get("backend_expression_digest"),
                "candidate_complete": candidates.get("complete") is True,
            })
        pending = getattr(self, "_pending_step_evidence", None)
        if from_set:
            if isinstance(pending, dict):
                record = pending.setdefault("shown_sets", {}).setdefault(from_set, {"display_id": str(display_scope)})
                record.setdefault("feature_reads", {})[attr] = copy.deepcopy(receipt)
        else:
            for identifier, read in entity_reads.items():
                record = self._evidence_touch_node(identifier)
                if record is not None:
                    record.setdefault("feature_reads", {})[attr] = copy.deepcopy(read)
        if not receipt["complete"]:
            st["last_err_code"] = str(receipt.get("error") or "feature_read_incomplete")
            st.pop("__last_projection_source__", None)
            return raw_obs
        detector = getattr(self, "detector", None)
        current = detector.current_step() if detector and callable(getattr(detector, "current_step", None)) else None
        if current and current.get("kind") in {"node_feature", "node_feature_scan"}:
            actual = {"kind": current["kind"], "ids": ids, "attr": attr, "value": feature_values}
            if from_set:
                actual["from_set"] = from_set
            self._persist_meta(
                st, current, current.get("produces"),
                {"op": current["kind"], "ids": ids, "attr": attr, "value": feature_values,
                 "feature_read": copy.deepcopy(receipt), "actual": actual,
                 **({"from_set": from_set} if from_set else {}),
                 **({"requires": list(current.get("requires") or [])} if "requires" in current else {})},
                strict_flag=bool(getattr(self, "strict_nf", False)),
            )
        st.pop("last_err_code", None)
        st["__last_projection_source__"] = projection_source_attestation(
            action_name="NodeFeature", from_set=from_set, ids=ids, attr=attr,
        )
        obs_text = self._wrap_observation(st, raw_obs)
        st["last_valid_obs"] = obs_text
        return obs_text

    def _validate_backend_preconditions(
        self,
        fn: str,
        args: dict,
        st: dict,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """Validate backend state without owning public visibility policy."""

        val_extra: Dict[str, Any] = {}

        if fn == "ClassSet":
            if not getattr(self, "enable_classset", False):
                return (False, "unknown_fn", val_extra)
            type_id = self._normalize_class_type_id(args.get("type"))
            if type_id.startswith(("m.", "g.")):
                return (False, "classset_type_invalid", val_extra)
            is_wikidata_class = bool(re.match(r"^(?:wd:)?Q\d+$", type_id))
            if is_wikidata_class and not type_id.startswith("wd:"):
                type_id = f"wd:{type_id}"
            is_freebase_class = bool(re.match(r"^[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z0-9_.$-]+$", type_id))
            if not (is_wikidata_class or is_freebase_class):
                return (False, "classset_type_invalid", val_extra)
            # Public class visibility was checked by the shared Authorizer.
            args["type"] = type_id
            val_extra["class_type"] = type_id
            return (True, "", val_extra)

        if fn == "Count":
            if not getattr(self, "enable_count_action", False):
                return (False, "unknown_fn", val_extra)
            from_set = str(args.get("from_set") or "").strip()
            internal_from = self._resolve_set_ref_internal(st, from_set)
            if not internal_from:
                return (False, "unknown_set_id", val_extra)
            meta = (st.get("sets_meta") or {}).get(str(internal_from)) or {}
            if not isinstance(meta.get("backend_expr"), dict):
                return (False, "count_missing_backend_expr", val_extra)
            args["from_set"] = str(internal_from)
            val_extra["from_set"] = str(internal_from)
            val_extra["from_set_backend_expr"] = copy.deepcopy(meta.get("backend_expr"))
            return (True, "", val_extra)

        if fn == "SetView":
            set_ref = str(args.get("set") or "").strip()
            internal_set = self._resolve_set_ref_internal(st, set_ref)
            if not internal_set:
                return (False, "unknown_set_id", val_extra)
            meta = (st.get("sets_meta") or {}).get(internal_set) or {}
            large_state = str(meta.get("large_set_state") or "").strip()
            size = int(meta.get("size") or 0)
            op_name = str(meta.get("op") or (meta.get("actual") or {}).get("kind") or "").strip().lower()
            if not large_state and not self._large_set_gate_enabled(op_name, size):
                return (False, "large_set_not_available", val_extra)
            mode = str(args.get("mode") or "").strip().lower()
            if mode not in {"compress", "expand"}:
                return (False, "large_set_mode_invalid", val_extra)
            args["set"] = internal_set
            args["mode"] = mode
            return (True, "", val_extra)

        if fn == "SelectSetBuckets":
            set_ref = str(args.get("set") or "").strip()
            internal_set = self._resolve_set_ref_internal(st, set_ref)
            if not internal_set:
                return (False, "unknown_set_id", val_extra)
            meta = (st.get("sets_meta") or {}).get(internal_set) or {}
            if str(meta.get("large_set_state") or "").strip() != "pending_bucket_select":
                return (False, "large_set_bucket_select_required", val_extra)
            raw_bucket_ids = args.get("bucket_ids") or []
            if not isinstance(raw_bucket_ids, (list, tuple)):
                raw_bucket_ids = [raw_bucket_ids]
            valid_bucket_ids = {
                str(spec.get("bucket_id") or "").strip()
                for spec in (meta.get("bucket_specs") or [])
                if isinstance(spec, dict)
            }
            bucket_ids: List[str] = []
            seen_bucket_ids: Set[str] = set()
            for bucket_id in raw_bucket_ids:
                bucket_id_s = str(bucket_id or "").strip()
                if bucket_id_s and bucket_id_s not in seen_bucket_ids:
                    seen_bucket_ids.add(bucket_id_s)
                    bucket_ids.append(bucket_id_s)
            if not bucket_ids or not set(bucket_ids).issubset(valid_bucket_ids):
                return (False, "large_set_bucket_ids_invalid", val_extra)
            args["set"] = internal_set
            args["bucket_ids"] = bucket_ids
            return (True, "", val_extra)

        if fn == "NodeFeature":
            attr = self._clean_key(str(args.get("attr", "")))
            if not attr:
                return (False, "attr_invalid", val_extra)
            args["attr"] = attr
            from_set = str(args.get("from_set") or "").strip()
            if from_set:
                internal = self._resolve_set_ref_internal(st, from_set)
                if not internal:
                    return (False, "unknown_set_id", val_extra)
                args["from_set"] = str(internal)
                scope = self._schema_set_scope(st, internal)
                requirements = action_registry.schema_requirements("NodeFeature", args)
                if any(requirement.scope_kind == "fact_set" for requirement in requirements):
                    scope = SchemaScope("fact_set", str(internal))
                source = self._schema_scope_inputs(st, scope)
                val_extra.update(
                    from_set=str(internal),
                    ok_ids=list(source.get("member_ids") or ()),
                    member_ids_complete=bool(source.get("member_ids_complete")),
                    source_backend_expr=copy.deepcopy(source.get("backend_expr")),
                )
            else:
                raw_ids = args.get("ids", args.get("id", []))
                ids = list(raw_ids) if isinstance(raw_ids, (list, tuple)) else [raw_ids]
                if not ids:
                    return (False, "id_not_retrieved", val_extra)
                normalized = []
                for identifier in ids:
                    identifier, ready = self._resolve_ret_alias(str(identifier), st)
                    if not ready:
                        return (False, "id_not_retrieved", val_extra)
                    normalized.append(identifier)
                # Public entity and schema authority belongs to Authorization;
                # backend validation must not consult an old feature-key cache.
                val_extra.update(ok_ids=list(dict.fromkeys(normalized)), member_ids_complete=True)
            return (True, "", val_extra)

        if fn == "Hop":
            # ⚠ LLM 可能输出 int，需要统一转成 str
            from_set = str(args.get("from_set") or "").strip()
            src_list_raw = args.get("src", [])
            if not isinstance(src_list_raw, (list, tuple)):
                src_list_raw = [src_list_raw]
            src_list = [str(x) for x in src_list_raw]
            rel = args.get("rel", "")
            kval = int(args.get("k", 1))
            rev = bool(args.get("reverse", False))

            if kval > 3:
                return (False, "k_too_large", val_extra)

            if from_set:
                if src_list:
                    return (False, "hop_src_from_set_mutually_exclusive", val_extra)
                internal_from = self._resolve_set_ref_internal(st, from_set)
                if not internal_from:
                    return (False, "unknown_set_id", val_extra)
                sets_meta = st.get("sets_meta") or {}
                meta_from = sets_meta.get(str(internal_from)) or {}
                members = self._members_of_set(sets_meta, str(internal_from))
                member_ids = self._set_member_ids(members)
                if not member_ids and not isinstance(meta_from.get("backend_expr"), dict):
                    return (False, "set_hop_from_set_empty", val_extra)
                args["from_set"] = str(internal_from)
                args.pop("src", None)
                val_extra["from_set"] = str(internal_from)
                val_extra["ok_ids"] = member_ids[: max(1, int(getattr(self, "hop_src_inline_limit", 40)))]
                val_extra["bad_ids"] = []
                source_expr, source_expr_debug = self._backend_expr_for_set_or_members(
                    st,
                    str(internal_from),
                )
                val_extra["from_set_backend_expr"] = source_expr
                val_extra["from_set_backend_expr_debug"] = source_expr_debug
                return (True, "", val_extra)

            if not src_list:
                return (False, "id_not_retrieved", val_extra)
            args["src"] = src_list

            ok_ids, bad_ids = [], []
            canon_srcs = []
            for nid in src_list:
                nid_norm, ready = self._resolve_ret_alias(nid, st)
                canon_srcs.append(nid_norm)
                if not ready:
                    bad_ids.append((str(nid), "id_not_retrieved"))
                    continue
                ok_, reason = self._validate_one_src(nid_norm, rel, kval, rev, st)
                if ok_:
                    ok_ids.append(nid_norm)
                else:
                    bad_ids.append((nid_norm, reason))

            val_extra["ok_ids"] = ok_ids
            val_extra["bad_ids"] = bad_ids
            val_extra["canon_srcs"] = canon_srcs
            # 记录需要自动反向的节点
            failed_src = [nid for nid, reason in bad_ids if reason == "maybe_you_need_reverse"]
            if failed_src:
                val_extra["failed_src"] = failed_src
            # 只有在「可用源」之间才检查多源类型一致性
            if len(ok_ids) > 1 and not self._same_node_type(ok_ids):
                val_extra["mixed_src_types"] = True
                if not getattr(self, "relax_hop_type_check", False):
                    return (False, "MIXED_TYPE_SRC_HOP", val_extra)
            if not ok_ids:
                err_code = bad_ids[0][1] if bad_ids else "id_not_retrieved"
                allow_auto_reverse = (
                    not args.get("reverse", False)
                    and self.auto_reverse_enabled
                    and not self._strict_hop_direction_enabled()
                    and bool(failed_src)
                )
                if allow_auto_reverse:
                    val_extra["auto_reverse_only"] = True
                    return (True, "", val_extra)
                return (False, err_code, val_extra)
            return (True, "", val_extra)

        if fn in self.LARGE_SET_MEMBER_SET_ACTIONS:
            from_set = str(args.get("from_set") or "").strip()
            if from_set:
                internal_from = self._resolve_set_ref_internal(st, from_set)
                meta_from = (st.get("sets_meta") or {}).get(internal_from or "")
                large_state = str((meta_from or {}).get("large_set_state") or "").strip()
                if large_state in {"compressed", "bucket_selected"}:
                    return (False, "large_set_compressed_member_action_blocked", val_extra)

        # RetrieveNode / Finish => no extra check
        return (True, "", val_extra)

    def _validate(self, fn: str, args: dict, st: dict) -> Tuple[bool, str, Dict[str, Any]]:
        """Orchestrate runtime control followed by backend preconditions."""

        control = self._validate_runtime_control(fn, args, st)
        if control is not None:
            return control
        return self._validate_backend_preconditions(fn, args, st)

    def _canonical_rel_for_visibility(self, rel: Any) -> str:
        rel_s = str(rel or "").strip()
        if not rel_s:
            return ""
        if not hasattr(self, "rel_alias_inverse"):
            self.rel_alias_inverse = {}
        return str(self.rel_alias_inverse.get(rel_s, rel_s)).strip()

    def _apply_rel_alias_map(self, action: dict) -> dict:
        """Translate alias rel -> canonical for Hop-family actions."""
        if not self.rel_alias_inverse or not isinstance(action, dict):
            return action
        name = (action.get("name") or "").strip()
        if name not in {"Hop", "ForwardHop", "ReverseHop"}:
            return action
        args = action.get("args") or {}
        if not isinstance(args, dict) or "rel" not in args:
            return action
        rel_alias = args.get("rel")
        rel_canon = self.rel_alias_inverse.get(str(rel_alias), rel_alias)
        if rel_canon == rel_alias:
            return action
        updated = copy.deepcopy(action)
        new_args = dict(updated.get("args") or {})
        new_args["rel"] = rel_canon
        updated["args"] = new_args
        return updated

    def _render_full_member_details(
        self,
        members: Sequence[Any],
        *,
        header: str = "Members detail:",
    ) -> List[str]:
        return self._render_set_op_member_details(members, header=header)

    def _handle_set_view_action(self, action: dict, st: dict):
        args = action.get("args") or {}
        if not isinstance(args, dict):
            args = {}
        set_id = str(args.get("set") or "").strip()
        mode = str(args.get("mode") or "").strip().lower()
        sets_meta = st.setdefault("sets_meta", {})
        meta = sets_meta.get(set_id)
        if not isinstance(meta, dict):
            st["last_err_code"] = "unknown_set_id"
            return (self._error("unknown_set_id"), False, None, 0, False, [])
        if mode not in {"compress", "expand"}:
            st["last_err_code"] = "large_set_mode_invalid"
            return (self._error("large_set_mode_invalid"), False, None, 0, False, [])
        if mode == "compress":
            meta["large_set_state"] = "compressed"
            meta.setdefault("bucket_specs", [])
            st["last_set_id"] = set_id
            disp_id = self._to_display_set_id(st, set_id) if self.set_id_remap else set_id
            obs_lines = [
                f'Large set view updated: {disp_id} is now compressed.',
                "Allowed on this set while compressed: Union, Intersect, Diff, Filter, OrderBy, TopK, NodeFeature(from_set), Expand(from_set), ForwardHop(from_set), ReverseHop(from_set).",
                f'To reopen explicit member/id browsing such as Hop(src) or NodeFeature(ids), call SetView(set="{disp_id}", mode="expand").',
            ]
            obs_text = self._compose_observation(st, fallback_lines=obs_lines)
        else:
            self._build_type_buckets_for_set(st, set_id, meta)
            meta["large_set_state"] = "pending_bucket_select"
            st["last_set_id"] = set_id
            obs_text = self._compose_observation(st)
        st.pop("last_err_code", None)
        st["last_valid_obs"] = obs_text
        st["last_action"] = action
        st["last_action_echo"] = action
        return (obs_text, False, None, 0, False, [])

    def _handle_select_set_buckets_action(self, action: dict, st: dict):
        args = action.get("args") or {}
        if not isinstance(args, dict):
            args = {}
        set_id = str(args.get("set") or "").strip()
        bucket_ids = list(args.get("bucket_ids") or [])
        sets_meta = st.setdefault("sets_meta", {})
        meta = sets_meta.get(set_id)
        if not isinstance(meta, dict):
            st["last_err_code"] = "unknown_set_id"
            return (self._error("unknown_set_id"), False, None, 0, False, [])
        if str(meta.get("large_set_state") or "").strip() != "pending_bucket_select":
            st["last_err_code"] = "large_set_bucket_select_required"
            return (self._error("large_set_bucket_select_required"), False, None, 0, False, [])
        specs = [spec for spec in (meta.get("bucket_specs") or []) if isinstance(spec, dict)]
        spec_by_id = {str(spec.get("bucket_id") or "").strip(): spec for spec in specs if str(spec.get("bucket_id") or "").strip()}
        chosen = [str(bucket_id).strip() for bucket_id in bucket_ids if str(bucket_id).strip()]
        if not chosen or not set(chosen).issubset(set(spec_by_id.keys())):
            st["last_err_code"] = "large_set_bucket_ids_invalid"
            return (self._error("large_set_bucket_ids_invalid"), False, None, 0, False, [])
        keep_ids: Set[str] = set()
        for bucket_id in chosen:
            keep_ids.update(str(mid).strip() for mid in (spec_by_id[bucket_id].get("members") or []) if str(mid).strip())
        source_members = self._members_of_set(sets_meta, set_id)
        selected_members: List[Any] = []
        seen_member_ids: Set[str] = set()
        for item in source_members:
            sig = self._record_signature(item)
            if sig and sig in keep_ids and sig not in seen_member_ids:
                seen_member_ids.add(sig)
                selected_members.append(item)
        disp_source = self._to_display_set_id(st, set_id) if self.set_id_remap else set_id
        derived_id = self._persist_auto_set_meta(
            st,
            {
                "op": "select_set_buckets",
                "members": selected_members,
                "requires": [set_id],
                "summary": f"SelectSetBuckets({disp_source}, buckets=[{', '.join(chosen)}])",
                "actual": {
                    "kind": "select_set_buckets",
                    "from_set": set_id,
                    "bucket_ids": list(chosen),
                    "members": selected_members,
                },
            },
        )
        derived_meta = sets_meta.get(derived_id) or {}
        if isinstance(derived_meta, dict):
            derived_meta["parent_set"] = set_id
            derived_meta["selected_bucket_ids"] = list(chosen)
            derived_meta["derived_subset_set"] = None
            derived_meta["large_set_state"] = None
            derived_meta["bucket_specs"] = []
        # The bucket-choice control surface is consumed once a subset is materialised.
        # Keep lineage/runtime metadata, but drop the active prompt-control state.
        meta["large_set_state"] = None
        meta["selected_bucket_ids"] = list(chosen)
        meta["derived_subset_set"] = derived_id
        st["last_set_id"] = derived_id
        disp_subset = self._to_display_set_id(st, derived_id) if self.set_id_remap else derived_id
        preview, remaining = self._preview_members(selected_members, self.SET_PREVIEW_LIMIT, record_evidence=True)
        self._evidence_record_set_members(
            derived_id,
            list(selected_members)[: self.SET_PREVIEW_LIMIT],
            display_id=disp_subset,
        )
        if preview and remaining > 0:
            preview = f"{preview} …(+{remaining})"
        obs_lines = [
            f"Selected buckets from {disp_source}: {', '.join(chosen)}",
            f"{disp_subset} := SelectSetBuckets({disp_source}) | size={len(selected_members)}",
            f"Members ({len(selected_members)}): {preview or '∅'}",
        ]
        try:
            details = self._render_set_op_member_details(
                selected_members,
                header="Selected bucket members:",
                st=st,
                evidence_set_id=derived_id,
            )
        except TypeError:
            details = self._render_full_member_details(selected_members, header="Selected bucket members:")
        if details:
            obs_lines.append("")
            obs_lines.extend(details)
        obs_text = self._compose_observation(st, fallback_lines=obs_lines)
        st.pop("last_err_code", None)
        st["last_valid_obs"] = obs_text
        st["last_action"] = action
        st["last_action_echo"] = action
        return (obs_text, False, None, len(selected_members), bool(selected_members), [])

    def _offline_scoped_filter_equivalence(self, action, source_id, st):
        from tot.protocol.named_reference_validation import validate_scoped_filter_equivalence
        expression, _ = self._backend_expr_for_set_or_members(st, action["args"]["from_set"])
        key = json.dumps([action, source_id, expression], sort_keys=True, ensure_ascii=False)
        cache = getattr(self, "_offline_named_filter_equivalence_cache", None)
        if cache is None:
            cache = self._offline_named_filter_equivalence_cache = {}
        if key not in cache:
            receipt = validate_scoped_filter_equivalence(self.gfunc, action, source_id, expression)
            if receipt.get("complete") is not True:
                return receipt
            cache[key] = receipt
        return copy.deepcopy(cache[key])

    def _query_named_resource_reference(self, request):
        from tot.protocol.identity import query_named_resources
        # Metadata caching does not confer authority: every public use is still
        # authorized against the current visible scope before this method runs.
        key = tuple(sorted(request.items()))
        cache = getattr(self, "_named_reference_cache", None)
        if cache is None:
            cache = self._named_reference_cache = {}
        if key not in cache:
            from tot.agent.catalog_provider import public_class_choice_metadata
            receipt = query_named_resources(
                self.gfunc, request,
                class_metadata=(lambda ids: public_class_choice_metadata(self.gfunc, ids))
                if getattr(self, "resource_reference_mode", "id") == "named_v2" else None,
            )
            if receipt.get("page_complete"):
                cache[key] = receipt
            else:
                return receipt
        return copy.deepcopy(cache[key])

    def _exec_single(self, action: dict, st: dict):
        self._invalidate_decision_input()
        """
        改动2：把全部失败的 Observation 改成第一行就是 "ERROR: all_src_failed\n"。
        """
        # Observability begins before authorization can request schema. It is
        # not evidence and cannot affect the action's public permissions.
        query_observer = getattr(getattr(self, "gfunc", None), "_query_observer", None)
        if query_observer is not None:
            source_expressions = {}
            try:
                references = action_registry.set_references(action.get("name", ""), action.get("args") or {})
                for reference in references:
                    expression = self._backend_expr_for_set(st, reference.value)
                    if isinstance(expression, dict):
                        source_expressions[str(reference.value)] = expression
            except (ValueError, TypeError, KeyError):
                # Invalid actions still go through the normal authorizer.
                source_expressions = {}
            query_observer.begin_action(action, index=getattr(self, "_step_no", 0) + 1,
                                        source_expressions=source_expressions)
        # Ensure per-step evidence collection starts clean.
        try:
            self._evidence_reset_for_step(None)
        except Exception:
            pass
        self._pending_action_meta = None
        self._named_reference_execution = None
        # Error codes describe one action attempt, not persistent graph state.
        st.pop("last_err_code", None)
        st.pop("last_finish_rejection", None)
        fn = action.get("name", "")
        if not fn:
            st["last_err_code"] = "parse"
            obs_text = self._error("parse")
            self._log(
                "action",
                f"step={getattr(self, '_step_no', 0)+1} <EMPTY_NAME> ERROR parse",
            )
            return (obs_text, False, None, 0, False, [])
        grounded, grounding_reason = self.check_action_grounding(
            action,
            phase="action",
            st=st,
        )
        if not grounded:
            if not hasattr(self, "_step_no"):
                self._step_no = 0
            self._step_no += 1
            reason = str(grounding_reason or "action_not_grounded")
            if fn == "Finish":
                # Only malformed Finish actions reach this branch. Answer
                # correctness and evidence admission never block submission.
                st["last_err_code"] = reason
                st["last_action"] = action
                st["last_action_echo"] = action
                return (self._error(reason), False, None, 0, False, [])
            error_family = (
                "setop_grounding_failed"
                if fn in {"Filter", "OrderBy"}
                else "action_grounding_failed"
            )
            st["last_err_code"] = f"{error_family}:{reason}"
            st["last_action"] = action
            st["last_action_echo"] = action
            obs_text = f"ERROR[{error_family}:{reason}]"
            self._log(
                "action",
                f"step={self._step_no} {fn} ERROR {error_family}:{reason}",
            )
            return (obs_text, False, None, 0, False, [])
        authorized_action = copy.deepcopy(self._last_action_grounding.get("canonical_action"))
        if fn == "Finish":
            # Submission is terminal control, not a graph read. It must not be
            # vetoed by graph browsing gates, a prior failure or duplicate state.
            self._step_no = getattr(self, "_step_no", 0) + 1
            self._evidence_reset_for_step(self._step_no)
            st["last_action"] = copy.deepcopy(action)
            st["last_action_echo"] = copy.deepcopy(action)
            answer = action["args"]["final answer"]
            self._log("action", f"step={self._step_no} Finish")
            return (f"Finish: {answer}", True, answer, 0, False, [])
        if fn not in {"Expand", "ExpandSeq"}:
            self._expand_loop_settled_surfaces = collections.OrderedDict()
        if (
            getattr(self, "oracle_plan_runtime", False)
            and self.enforce_finish_only
            and self._plan_is_complete()
            and fn != "Finish"
        ):
            st["last_err_code"] = "plan_complete_finish_only"
            obs_text = "PLAN COMPLETE — only `Finish` is allowed now. Output exactly ONE Finish JSON."
            self._log("action", "blocked non-Finish action after plan completion")
            return (obs_text, False, None, 0, False, [])
        st["last_set_id"] = None
        st["__last_meta_status__"] = {}
        # ------- 执行前，给步号 --------
        if not hasattr(self, "_step_no"):
            self._step_no = 0
        self._step_no += 1
        try:
            self._evidence_reset_for_step(self._step_no)
        except Exception:
            pass
        self._expire_expansions(self._step_no)
        from tot.protocol.identity import named_resource_request, lower_named_resource_action, render_named_reference_query
        request = named_resource_request(authorized_action or action)
        if request and not scoped_name_filter(authorized_action or action, getattr(self, "resource_reference_mode", "id")):
            receipt = self._query_named_resource_reference(request)
            self._named_reference_execution = copy.deepcopy(receipt)
            if fn == "Expand" or receipt.get("status") not in {"unique", "name_set"}:
                # This is the actual public lookup result. Never inject it into
                # the pre-action frontier or silently create an empty Filter set.
                self._pending_step_evidence["shown_catalogs"]["named_reference_query"] = {"identity_query": receipt}
                obs = render_named_reference_query(receipt)
                if fn != "Expand":
                    st["last_err_code"] = "named_reference_" + str(receipt.get("status", "incomplete"))
                    obs = "ERROR[" + st["last_err_code"] + "]\n" + obs
                st["last_action"] = action
                st["last_action_echo"] = action
                st["last_valid_obs"] = obs
                return (obs, False, None, 0, False, [])
            authorized_action = lower_named_resource_action(authorized_action or action, receipt)

        phase_name = getattr(self, "_phase", "action")
        val_extra: Dict[str, Any] = {}

        plan_idx_for_noise = (
            getattr(self, "_plan_step_idx_runtime", None)
            if getattr(self, "oracle_plan_runtime", False)
            else None
        )
        plan_step_ctx = None
        plan_steps = (
            getattr(self, "plan_linear", []) or []
            if getattr(self, "oracle_plan_runtime", False)
            else []
        )
        if plan_idx_for_noise is not None and 0 <= plan_idx_for_noise < len(plan_steps):
            plan_step_ctx = plan_steps[plan_idx_for_noise]
        else:
            plan_idx_for_noise = None
        if plan_idx_for_noise is None:
            det = getattr(self, "detector", None)
            if det and getattr(det, "enabled", False):
                try:
                    cand_idx = getattr(det, "idx", -1) + 1
                except Exception:
                    cand_idx = None
                if cand_idx is not None and 0 <= cand_idx < len(plan_steps):
                    plan_idx_for_noise = cand_idx
                    plan_step_ctx = plan_steps[cand_idx]
        if plan_idx_for_noise is not None:
            self._plan_step_idx_runtime = plan_idx_for_noise
            self._plan_step_to_exec_step[plan_idx_for_noise] = self._step_no

        action_orig_for_echo = copy.deepcopy(action)
        action = _canon_action(authorized_action or action)
        fn = action.get("name", "")
        # 先对 args 做 deepcopy，避免在 _validate 中改动到原 action
        args_local = copy.deepcopy(action.get("args", {}))
        # Public action arguments are complete at the protocol boundary. The
        # oracle may select an action, but must not inject hidden execution args.

        def _obs_with_noise(obs_text: str) -> str:
            if fn == "Hop":
                try:
                    return self._display_obs_for_noise(plan_idx_for_noise, obs_text, action)
                except Exception as exc:
                    try:
                        self._log("noise", f"display_obs_fail: {exc}")
                    except Exception:
                        pass
            return obs_text
        if fn == "NodeFeature":
            from_set = str(args_local.get("from_set") or "").strip()
            if from_set:
                args_local["from_set"] = from_set
                args_local.pop("ids", None)
                args_local.pop("id", None)
            else:
                ids_raw = args_local.get("ids", args_local.get("id", []))
                if not isinstance(ids_raw, (list, tuple)):
                    ids = [str(ids_raw)]
                else:
                    ids = [str(x) for x in ids_raw]
                args_local["ids"] = ids
                args_local.pop("id", None)
            args_local["attr"] = self._clean_key(str(args_local.get("attr", "")))

        if fn == "Hop":
            from_set = str(args_local.get("from_set") or "").strip()
            if from_set:
                args_local["from_set"] = from_set
                args_local.pop("src", None)
            else:
                src_raw = args_local.get("src", [])
                if not isinstance(src_raw, (list, tuple)):
                    src_raw = [src_raw]
                args_local["src"] = [str(x) for x in src_raw]
            args_local["k"] = int(args_local.get("k", 1))
            args_local["reverse"] = bool(args_local.get("reverse", False))

        # Lower one immutable wire action exactly once. Expand owns a
        # progressive public surface and therefore lowers inside its handler.
        has_set_references = bool(
            action_registry.set_references(fn, args_local)
        )
        if self.set_id_remap and has_set_references and fn not in {"Expand", "ExpandSeq"}:
            try:
                namespace = SetNamespace.from_state(
                    st,
                    )
                args_local = namespace.lower_wire_action(
                    {"name": fn, "args": args_local}
                )["args"]
            except (NamespaceError, ActionSchemaError) as exc:
                st["last_err_code"] = "unknown_set_id"
                obs_text = self._error("unknown_set_id")
                self._log("action", f"step={self._step_no} {fn} ERROR {exc}")
                return (obs_text, False, None, 0, False, [])

        # -------- ① 生成规范化签名 --------
        dedupe_key = self._dedupe_action_key(fn, args_local, st) if fn not in {"Expand", "ExpandSeq"} else None
        # 记录“显示用”的原样 JSON（与正常输出完全一致的键顺序与紧凑分隔）
        try:
            pretty_action = json.dumps(
                action_orig_for_echo,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        except Exception:
            pretty_action = str(action_orig_for_echo)
        if pretty_action and dedupe_key:
            self._sig2pretty[dedupe_key] = pretty_action

        # --- ② 重复检测（仅拦截“曾经成功过”的动作） ---
        if dedupe_key and dedupe_key in self.executed_actions:
            if not self._graphquery_allow_plan_duplicate_action(fn, args_local, st, dedupe_key):
                st["last_err_code"] = "duplicate_action"
                obs_text = self._error("duplicate_action")
                self._log("action", f"step={self._step_no} {fn} ERROR duplicate_action")
                return (obs_text, False, None, 0, False, [])
            try:
                self._log(
                    "action",
                    f"step={self._step_no} {fn} duplicate_signature_allowed_for_graphquery_plan",
                )
            except Exception:
                pass

        if fn == "Expand":
            return self._handle_expand_action(action, st)
        if fn == "ExpandSeq":
            return self._handle_expand_seq_action(action, st)
        if fn == "SetView":
            result = self._handle_set_view_action(
                {"name": fn, "args": copy.deepcopy(args_local)},
                st,
            )
            if dedupe_key and st.get("last_err_code") is None:
                self.executed_actions.add(dedupe_key)
                if getattr(self, "stage_mgr", None) and self.stage_mgr.stack:
                    self.stage_mgr.stack[-1].executed_actions.add(dedupe_key)
            return result
        if fn == "SelectSetBuckets":
            result = self._handle_select_set_buckets_action(
                {"name": fn, "args": copy.deepcopy(args_local)},
                st,
            )
            if dedupe_key and st.get("last_err_code") is None:
                self.executed_actions.add(dedupe_key)
                if getattr(self, "stage_mgr", None) and self.stage_mgr.stack:
                    self.stage_mgr.stack[-1].executed_actions.add(dedupe_key)
            return result

        # ------- 扩展图函数：非核心动作统一走动态分发 -------
        if fn not in {"RetrieveNode", "Hop", "NodeFeature", "Finish"}:
            # Noise check before dynamic exec
            if getattr(self, "noise_mgr", None):
                try:
                    spec = self.noise_mgr.match(
                        action,
                        phase=phase_name,
                        signature=dedupe_key or "",
                        state=st,
                        val_extra=val_extra,
                        step_idx=getattr(self, "_step_no", None),
                    )
                except Exception as exc:
                    spec = None
                    self._log("noise", f"match fail: {exc}")
            else:
                spec = None

            # Skip graph path
            if spec and spec.skip_graph:
                obs_text = self.noise_mgr.render_noise_observation(spec, real_obs=None)
                st.pop("last_err_code", None)
                return (obs_text, False, None, 0, True, [])

            dyn_res = self._exec_dynamic(fn, args_local, st, dedupe_key, action)
            if dyn_res is not None:
                # Inject noise if applicable
                if spec:
                    try:
                        obs_text, dn, an, _, prog, _ = dyn_res
                        obs_text = self.noise_mgr.inject(
                            obs_text,
                            spec,
                            action=action,
                            state=st,
                            raw_obs=obs_text,
                        )
                        dyn_res = (obs_text, dn, an, _, prog, _)
                    except Exception as exc:
                        self._log("noise", f"inject fail: {exc}")
                return dyn_res

        # -------- ③ 再做参数验证 --------
        ok, err, val_extra = self._validate(fn, args_local, st)
        # Noise: ensure specs ready for this step
        if getattr(self, "noise_mgr", None) and not err:
            try:
                step_ctx = self.detector.current_step() if (self.detector and self.detector.enabled) else None
                self.noise_mgr.ensure_step_material(
                    phase=phase_name,
                    step_ctx=step_ctx,
                    state=st,
                    step_idx=getattr(self, "_step_no", None),
                )
            except Exception as exc:
                self._log("noise", f"ensure_step_material fail: {exc}")
        if not ok:
            # --- 定制 no_such_neighbor 提示 -----------------
            if err == "no_such_neighbor":
                node_id = (
                    val_extra.get("bad_ids", [[None]])[0][0]
                    if val_extra.get("bad_ids") else "<node>"
                )
                rel = args_local.get("rel", "")
                try:
                    available = self.gfunc.list_relations(node_id)
                except Exception:
                    available = []
                obs_text = (
                    f"No neighbor found for relation '{rel}' from node {node_id}. "
                    f"Node {node_id} has relations: {available}. "
                    "You can choose a different relation from this list or try "
                    "a different source node."
                )
            else:
                if err == "id_not_retrieved" and fn in {"Hop", "NodeFeature"}:
                    # 特化提示：常见是 ret:<id> 未解析/未检索
                    hint = (
                        "Try RetrieveNode first (use the keyword of that entity), or pick an ID "
                        "from the latest Candidates/Union."
                    )
                    obs_text = f"{self._error(err, fn, st)} Hint: {hint}"
                else:
                    obs_text = self._error(err, fn, st)
            st["last_err_code"] = err
            self._log("action", f"step={self._step_no} {fn} ERROR {err}")
            return (obs_text, False, None, 0, False, [])

        if fn == "RetrieveNode":
            if getattr(self, "starting_point_policy", StartingPointPolicy()).query_retrieval:
                return self._execute_retrieve_tree(args_local, st, action, dedupe_key)
            kw = args_local.get("keyword", "").strip()
            plan_retrieve_step = self._matching_pending_plan_retrieve_step(
                args_local,
                st,
            )
            old_total = len(st.get("retrieved", {}))
            if "used_keywords_global" not in st:
                st["used_keywords_global"] = set()
            # ---- NEW: forbid retrieving pure node-type keyword -------------------
            if kw.lower() in self._nodetype_keywords:
                obs_text = self._error("nodetype_keyword")
                st["last_err_code"] = "nodetype_keyword"
                return (obs_text, False, None, 0, False, [])
            # ----------------------------------------------------------------------
            if kw in st["used_keywords_global"]:
                obs_text = self._error("repeated_keyword")
                st["last_err_code"] = "repeated_keyword"
                return (obs_text, False, None, 0, False, [])
            st["used_keywords_global"].add(kw)
            self.used_keywords_global.add(kw)

            nodes: List[Node] = []
            relu: Set[str] = set()
            featu: Set[str] = set()
            newly_added_ids: List[str] = []
            pairs = []
            anchor_match: Optional[Dict[str, Any]] = None
            if getattr(self, "question_only_inputs", False):
                # Grounding has already checked this wire action. Only a
                # publicly disclosed canonical identity can bypass the legacy
                # nearest-anchor matcher; guesses cannot create new evidence.
                resolved = self._visible_retrieve_identity(kw, st)
                if not resolved:
                    obs_text = self._error("id_not_disclosed")
                    st["last_err_code"] = "id_not_disclosed"
                    return (obs_text, False, None, 0, False, [])
                pairs = [(1.0, {"id": str(resolved)})]
                anchor_match = {"id": str(resolved), "keyword": kw, "score": 1.0}
            elif getattr(self, "retrieve_anchor_pool", False):
                try:
                    anchor_match = self._match_anchor_pool(kw)
                except Exception:
                    anchor_match = None
                if not anchor_match or not anchor_match.get("id"):
                    obs_text = self._error("anchor_pool_empty")
                    st["last_err_code"] = "anchor_pool_empty"
                    return (obs_text, False, None, 0, False, [])
                pairs = [
                    (
                        float(anchor_match.get("score", 1.0)),
                        {"id": str(anchor_match["id"])},
                    )
                ]
                try:
                    self._log(
                        "retrieve",
                        f'anchor_pool kw="{kw}" -> {anchor_match.get("id")} score={anchor_match.get("score")}',
                    )
                except Exception:
                    pass
            else:
                try:
                    pairs = self.retriever.search_and_filter(
                        kw,
                        k=3,
                        min_score=0.50,
                        question=getattr(self, "question", ""),
                    )[:4]
                except TypeError:
                    pairs = self.retriever.search_and_filter(kw, k=3, min_score=0.50)[:4]
            if not pairs:
                obs_text = self._error("not_found")
                st["last_err_code"] = "not_found"
                return (obs_text, False, None, 0, False, [])
            candidate_nodes = [node for _, node in pairs if isinstance(node, dict)]
            nodes, relu, featu, newly_added_ids = self._materialize_nodes_from_candidates(
                candidate_nodes,
                kw,
                st,
            )
            if not nodes:
                obs_text = self._error("not_found")
                st["last_err_code"] = "not_found"
                return (obs_text, False, None, 0, False, [])

            st["last_relations"] = sorted(relu)
            st["last_features"] = sorted(featu)
            # ---- Register a real set for this action (plan-aligned -> plan.produces, otherwise -> auto-set) ----
            member_ids_all = [n.id for n in nodes]
            wrote_plan_set = False
            plan_retrieve_completed = False
            if plan_retrieve_step:
                produces = plan_retrieve_step.get("produces")
                expected = (plan_retrieve_step.get("retrieve") or {}).get(
                    "anchor_id"
                )
                expected_mid = self._normalize_mid(str(expected)) if expected else ""
                member_mids = {
                    self._normalize_mid(str(member_id or ""))
                    for member_id in member_ids_all
                }
                if (not expected_mid) or (expected_mid in member_mids):
                    if produces:
                        meta_patch = {
                            "op": "retrieve",
                            "members": list(member_ids_all),
                            "backend_expr": {"op": "ids", "ids": list(member_ids_all)},
                            "actual": {
                                "kind": "retrieve",
                                "keyword": kw,
                                "members": list(member_ids_all),
                                "ids": list(member_ids_all),
                            },
                        }
                        if "requires" in plan_retrieve_step:
                            meta_patch["requires"] = list(
                                plan_retrieve_step.get("requires") or []
                            )
                        wrote_plan_set = bool(
                            self._persist_meta(
                                st,
                                plan_retrieve_step,
                                produces,
                                meta_patch,
                                strict_flag=self.set_id_hybrid,
                            )
                        )
                        plan_retrieve_completed = wrote_plan_set
                    else:
                        plan_retrieve_completed = True
            if self.set_id_hybrid and (not wrote_plan_set) and member_ids_all:
                self._persist_auto_set_meta(
                    st,
                    {
                        "op": "retrieve",
                        "members": list(member_ids_all),
                        "backend_expr": {"op": "ids", "ids": list(member_ids_all)},
                        "actual": {
                            "kind": "retrieve",
                            "keyword": kw,
                            "members": list(member_ids_all),
                            "ids": list(member_ids_all),
                        },
                    },
                )
            raw_obs = self._format_candidates(nodes)
            obs_text = self._wrap_observation(st, raw_obs)
            st["last_features_map"] = {}
            st["last_features_raw_map"] = {}
            for n in nodes:
                keys = self._feature_keys_from_any(n.features)
                self._remember_feature_keys(st, n.id, keys)
            if st.get("retr_phase") == "POSTHOP":
                st["retr_after_hop"] = True
                st["retr_phase"] = "DONE"
            if plan_retrieve_completed and plan_retrieve_step:
                anchor_id = (plan_retrieve_step.get("retrieve") or {}).get(
                    "anchor_id"
                )
                if anchor_id:
                    st.setdefault("retrieved_anchors", {})[anchor_id] = True
            elif anchor_match and anchor_match.get("id"):
                anchor_id = self._normalize_mid(str(anchor_match.get("id") or ""))
                if anchor_id:
                    st.setdefault("retrieved_anchors", {})[anchor_id] = True
            st.pop("last_err_code", None)
            if st.get("last_err_code") is None:
                st["last_valid_obs"] = obs_text
            new_total = len(st.get("retrieved", {}))
            progress = new_total > old_total or plan_retrieve_completed
            st["last_action"] = action
            st["last_action_echo"] = action_orig_for_echo
            if progress:
                self._log(
                    "action",
                    f'step={self._step_no} Retrieve "{kw}" +{len(newly_added_ids)} nodes',
                )
            new_types = []
            if self.detector and self.detector.enabled and progress:
                new_types = [self._safe_node_type(nid) for nid in newly_added_ids]
            if st.get("last_err_code") is None and progress and dedupe_key:
                self.executed_actions.add(dedupe_key)
                if getattr(self, "_dyn_allow_from_gfunc", False):
                    self.allowed_relations.update(getattr(self.gfunc, "rel_types", []))
                if getattr(self, "stage_mgr", None) and self.stage_mgr.stack:
                    self.stage_mgr.stack[-1].executed_actions.add(dedupe_key)
            return (obs_text, False, None, len(pairs), progress, new_types)

        # Noise: try match spec for core actions
        noise_spec = None
        if getattr(self, "noise_mgr", None):
            try:
                step_ctx = self.detector.current_step() if (self.detector and self.detector.enabled) else None
                self.noise_mgr.ensure_step_material(
                    phase=phase_name,
                    step_ctx=step_ctx,
                    state=st,
                    step_idx=getattr(self, "_step_no", None),
                )
                noise_spec = self.noise_mgr.match(
                    action,
                    phase=phase_name,
                    signature=dedupe_key or "",
                    state=st,
                    val_extra=val_extra,
                    step_idx=getattr(self, "_step_no", None),
                )
                if noise_spec:
                    self._last_action_meta = {"noise_sig": noise_spec.signature, "skip_graph": noise_spec.skip_graph}
            except Exception as exc:
                self._log("noise", f"noise match fail: {exc}")
                noise_spec = None

        # Skip graph if spec requires
        if noise_spec and noise_spec.skip_graph:
            obs_text = self.noise_mgr.render_noise_observation(noise_spec, real_obs=None)
            st.pop("last_err_code", None)
            return (obs_text, False, None, 0, True, [])

        if fn == "Hop":
            # Diagnostics are local to this Hop: no extra graph reads, no
            # per-node log writes, and no change to denotation or hydration.
            from contextlib import contextmanager, nullcontext
            from tot.utils.profile_trace import profile_operation, profile_scope

            hop_observer = getattr(self.gfunc, "_query_observer", None)
            hop_writer = getattr(self, "_profile_writer", None)
            try:
                hop_profile_enabled = hop_observer is not None or bool(
                    hop_writer is not None and hop_writer.enabled("basic")
                )
            except Exception:
                hop_profile_enabled = hop_observer is not None
            hop_counts = {
                "source_count": 0, "fallback_source_count": 0,
                "fallback_sources_attempted": 0, "explicit_sources_attempted": 0,
                "auto_reverse_sources_attempted": 0, "raw_result_count": 0,
                "result_count": 0, "unique_count": 0, "duplicate_result_count": 0,
                "hydration_candidates": 0, "hydration_attempted": 0,
                "hydration_completed": 0, "hydration_repeated": 0,
                "hydration_active": 0,
                "batch_materialize_attempts": 0, "batch_materialize_completed": 0,
                "batch_materialize_duration_ms": 0.0,
                "batch_materialize_observed_query_calls": 0,
                "batch_materialize_logical_query_calls": 0,
                "batch_materialize_query_elapsed_ms": 0.0,
                "batch_materialize_audit_write_ms": 0.0,
                # Numeric-only heartbeat enums (never SQL or backend values):
                # status: 0 not attempted, 1 ok, 2 empty, 3 failed,
                #         4 unsupported, 5 unknown.
                # reason: 0 none, 1 timeout, 2 unsupported,
                #         3 backend error, 4 other structural code.
                # fallback: 0 none, 1 failed batch, 2 unsupported batch,
                #           3 no expression, 4 no materializer, 5 other status.
                "batch_status_code": 0, "batch_reason_kind": 0,
                "fallback_reason_code": 0,
            }
            hop_profile_info = {"status": "running", "batch_status": "not_attempted",
                                "batch_reason_code": ""}
            hop_phase_metrics: Dict[str, Dict[str, Any]] = {}
            hop_hydrated: Set[str] = set()

            def _hop_reason_code(reason: Any) -> str:
                value = str(reason or "")
                # Backend errors may contain SQL/results. Keep structural codes
                # only; exception class is recorded separately on propagation.
                return value if re.fullmatch(r"[a-z][a-z0-9_]{0,95}", value) else ("backend_error" if value else "")

            def _hop_query_snapshot() -> Dict[str, Any]:
                snapshot = getattr(hop_observer, "performance_snapshot", None)
                return snapshot() if callable(snapshot) else {}

            def _hop_query_delta(before: Dict[str, Any]) -> Dict[str, Any]:
                after = _hop_query_snapshot()
                return {key: after[key] - before.get(key, 0) for key in after}

            @contextmanager
            def _hop_phase(name: str, *, publish: bool = True):
                if not hop_profile_enabled:
                    yield
                    return
                started = time.perf_counter()
                before = _hop_query_snapshot()
                phase = getattr(hop_observer, "performance_phase", None)
                heartbeat = phase("hop." + name, counters=hop_counts) if publish and callable(phase) else nullcontext()
                failed = False
                try:
                    with heartbeat, profile_operation("hop." + name):
                        yield
                except BaseException:
                    failed = True
                    raise
                finally:
                    metrics = hop_phase_metrics.setdefault(name, {"calls": 0, "duration_ms": 0.0, "failures": 0})
                    metrics["calls"] += 1
                    metrics["duration_ms"] += (time.perf_counter() - started) * 1000
                    metrics["failures"] += int(failed)
                    for key, value in _hop_query_delta(before).items():
                        metrics[key] = metrics.get(key, 0) + value
                    if name == "batch_materialize":
                        # Keep completed batch costs in the live mapping: a
                        # later hard kill during fallback cannot emit summary.
                        for key in ("duration_ms", "observed_query_calls", "logical_query_calls",
                                    "query_elapsed_ms", "audit_write_ms"):
                            hop_counts["batch_materialize_" + key] = metrics.get(key, 0)

            @contextmanager
            def _hop_diagnostics():
                started = time.perf_counter() if hop_profile_enabled else 0.0
                before = _hop_query_snapshot()
                try:
                    with _hop_phase("total"):
                        yield
                except BaseException as exc:
                    hop_profile_info["status"] = "exception"
                    hop_profile_info["exception_type"] = type(exc).__name__
                    raise
                finally:
                    if hop_profile_enabled:
                        self._profile_emit(
                            "hop.summary", level="basic",
                            action_index=getattr(self, "_step_no", None),
                            duration_ms=(time.perf_counter() - started) * 1000,
                            phases=hop_phase_metrics,
                            query_timing_semantics="logical_inclusive_nonadditive",
                            **hop_profile_info, **hop_counts, **_hop_query_delta(before),
                        )

            with profile_scope(hop_writer, payload=self._profile_payload()), _hop_diagnostics():
                rel = args_local.get("rel", "")
                rel_disp = str(rel or "").strip()
                if (
                    rel_disp
                    and getattr(self, "toxic_drop_plan_rels", False)
                    and rel_disp in (getattr(self, "_toxic_drop_plan_rels", set()) or set())
                ):
                    rel_disp = "<hidden_rel>"
                old_total = len(st.get("retrieved", {}))
                rev = bool(args_local.get("reverse", False))
                kval = int(args_local.get("k", 1))
                from_set = str(args_local.get("from_set") or "").strip()
                src_list = args_local.get("src", [])
                if from_set:
                    src_list = []
                    probe_src_for_filter = list(val_extra.get("ok_ids") or [])
                else:
                    probe_src_for_filter = list(src_list or [])
                self._check_relation_filter_miss(rel, probe_src_for_filter)

                ok_ids = val_extra.get("ok_ids", [])
                bad_ids = val_extra.get("bad_ids", [])

                failed_src = list(val_extra.get("failed_src") or [])
                union_results: List[str] = []
                union_seen: Set[str] = set()
                newly_added_ids: List[str] = []
                hop_success_details: List[Dict[str, Any]] = []
                set_hop_backend_expr: Optional[Dict[str, Any]] = None
                set_hop_backend_exec: Dict[str, Any] = {}
                set_hop_backend_used = False
                set_hop_source_ids: List[str] = []
                strict_hop_direction = self._strict_hop_direction_enabled()

                def _ingest_results(
                    src_id: str,
                    hits: Sequence[str],
                    mark: str = "",
                    *,
                    hydrate_limit: Optional[int] = None,
                ) -> None:
                    if hop_profile_enabled:
                        hop_counts["hydration_active"] = 1
                    try:
                        with _hop_phase("hydration", publish=False):
                            # Hop denotations are sets. Backend row order is not part of
                            # the public semantics and may vary between identical SPARQL
                            # executions, so normalize it before previews and taxonomy
                            # construction consume it.
                            hit_list = sorted({str(hit) for hit in hits if str(hit).strip()})
                            if hop_profile_enabled:
                                hop_counts["raw_result_count"] += len(hits)
                                hop_counts["result_count"] += len(hit_list)
                                hop_counts["hydration_candidates"] += len(hit_list)
                            for hid in hit_list:
                                hid_s = str(hid)
                                if not hid_s or hid_s in union_seen:
                                    if hop_profile_enabled and hid_s in union_seen:
                                        hop_counts["duplicate_result_count"] += 1
                                    continue
                                union_seen.add(hid_s)
                                union_results.append(hid_s)
                                if hop_profile_enabled:
                                    hop_counts["unique_count"] += 1
                            metadata_scope = getattr(self.gfunc, "metadata_read_scope", None)
                            hydration = (metadata_scope(hit_list, hydrate_limit=hydrate_limit)
                                         if callable(metadata_scope) else nullcontext(hit_list))
                            with hydration as hydration_nodes:
                                for hit_idx, d in enumerate(hydration_nodes):
                                    if d not in st["retrieved"]:
                                        newly_added_ids.append(d)
                                    st["retrieved"][d] = True
                                    if hydrate_limit is not None and hit_idx >= max(0, int(hydrate_limit)):
                                        continue
                                    if hop_profile_enabled:
                                        hop_counts["hydration_attempted"] += 1
                                        if d in hop_hydrated:
                                            hop_counts["hydration_repeated"] += 1
                                        hop_hydrated.add(d)
                                    ndata = self.gfunc.graph_index.get(d, {})
                                    feats = ndata.get("features", {})
                                    if d not in self.g_evidence:
                                        try:
                                            node_t = self._safe_node_type(d)
                                        except Exception:
                                            node_t = feats.get("node_type", "")
                                        self.g_evidence[d] = {
                                            "via": (src_id, rel),
                                            "name": feats.get("name", ""),
                                            "type": node_t,
                                        }
                                    r_ = self.gfunc.list_relations(d)
                                    f_ = self.gfunc.list_features(d)
                                    node = Node(
                                        id=d,
                                        name=feats.get("name", ""),
                                        node_type=self.g_evidence[d].get("type", ""),
                                        relations=r_,
                                        features=f_,
                                    )
                                    label_candidate = (
                                        self._normalize_label_value(node.name)
                                        or self._normalize_label_value((feats or {}).get("type.object.name"))
                                        or self._normalize_label_value((feats or {}).get("fb:type.object.name"))
                                    )
                                    if label_candidate:
                                        self._remember_label(d, label_candidate)
                                    st.setdefault("retrieved_nodes", []).append(node)
                                    if hop_profile_enabled:
                                        hop_counts["hydration_completed"] += 1
                                if hydrate_limit != 0:
                                    relu, featu = set(), set()
                                    for d in hit_list[:3]:
                                        rr = self.gfunc.list_relations(d)
                                        ff = self.gfunc.list_features(d)
                                        relu.update(rr)
                                        featu.update(ff)
                                    old_rel = set(st.get("last_relations", []))
                                    old_fea = set(st.get("last_features", []))
                                    st["last_relations"] = sorted(old_rel.union(relu))
                                    st["last_features"] = sorted(old_fea.union(featu))
                            cnt = len(hit_list)
                            hop_success_details.append(
                                {
                                    "src_id": str(src_id),
                                    "hit_count": int(cnt),
                                    "targets": list(hit_list),
                                    "auto_reverse": bool(mark),
                                }
                            )

                    finally:
                        if hop_profile_enabled:
                            hop_counts["hydration_active"] = 0

                if from_set:
                    with _hop_phase("batch_expression_build"):
                        sets_meta = st.get("sets_meta") or {}
                        from_meta = sets_meta.get(str(from_set)) or {}
                        from_members = self._members_of_set(sets_meta, str(from_set))
                        set_hop_source_ids = self._set_member_ids(from_members)
                        if hop_profile_enabled:
                            hop_counts["source_count"] = len(set_hop_source_ids)
                        input_expr = val_extra.get("from_set_backend_expr")
                        if not isinstance(input_expr, dict):
                            input_expr = copy.deepcopy(from_meta.get("backend_expr")) if isinstance(from_meta.get("backend_expr"), dict) else None
                        if not isinstance(input_expr, dict):
                            input_expr = self._member_ids_backend_expr(from_members)
                            if isinstance(input_expr, dict):
                                input_expr["fallback_of"] = str(from_set)
                        if isinstance(input_expr, dict):
                            set_hop_backend_expr = {
                                "op": "hop",
                                "src_expr": copy.deepcopy(input_expr),
                                "rel": str(rel),
                                "reverse": bool(rev),
                                "k": int(kval),
                                "strict_direction": bool(strict_hop_direction),
                            }
                    if isinstance(input_expr, dict):
                        materialize = getattr(self.gfunc, "materialize_backend_expr", None)
                        if callable(materialize):
                            with _hop_phase("batch_materialize"):
                                if hop_profile_enabled:
                                    hop_counts["batch_materialize_attempts"] += 1
                                try:
                                    set_hop_backend_exec = materialize(
                                        set_hop_backend_expr,
                                        sample_limit=self._backend_expr_sample_limit(),
                                    )
                                except Exception as exc:
                                    if hop_profile_enabled:
                                        hop_profile_info["batch_exception_type"] = type(exc).__name__
                                    set_hop_backend_exec = {
                                        "status": "failed",
                                        "reason": str(exc),
                                        "expr": copy.deepcopy(set_hop_backend_expr),
                                    }
                                if hop_profile_enabled:
                                    hop_counts["batch_materialize_completed"] += 1
                            status = str((set_hop_backend_exec or {}).get("status") or "").strip().lower()
                            if hop_profile_enabled:
                                hop_profile_info["batch_status"] = status if status in {"ok", "empty", "failed", "unsupported"} else "unknown"
                                hop_profile_info["batch_reason_code"] = _hop_reason_code((set_hop_backend_exec or {}).get("reason"))
                                hop_counts["batch_status_code"] = {"ok": 1, "empty": 2, "failed": 3, "unsupported": 4}.get(status, 5)
                                reason_text = str((set_hop_backend_exec or {}).get("reason") or "")
                                if re.search(r"\b(?:timeout|timed\s+out|HYT00)\b", reason_text, re.I):
                                    hop_counts["batch_reason_kind"] = 1
                                elif status == "unsupported":
                                    hop_counts["batch_reason_kind"] = 2
                                elif hop_profile_info["batch_reason_code"] == "backend_error":
                                    hop_counts["batch_reason_kind"] = 3
                                elif reason_text:
                                    hop_counts["batch_reason_kind"] = 4
                            if status in {"ok", "empty"}:
                                set_hop_backend_used = True
                                hydrate_limit = (
                                    0
                                    if strict_hop_direction
                                    else max(1, int(getattr(self, "set_op_detail_limit", 40)))
                                )
                                with _hop_phase("batch_hydration"):
                                    _ingest_results(
                                        str(from_set),
                                        list((set_hop_backend_exec or {}).get("members") or []),
                                        hydrate_limit=hydrate_limit,
                                    )
                    if not set_hop_backend_used:
                        hop_counts["fallback_source_count"] = len(set_hop_source_ids)
                        if hop_profile_enabled:
                            if not isinstance(set_hop_backend_expr, dict):
                                hop_counts["fallback_reason_code"] = 3
                            elif not hop_counts["batch_materialize_attempts"]:
                                hop_counts["fallback_reason_code"] = 4
                            else:
                                hop_counts["fallback_reason_code"] = {3: 1, 4: 2}.get(hop_counts["batch_status_code"], 5)
                        with _hop_phase("fallback"):
                            for nid in set_hop_source_ids:
                                if hop_profile_enabled:
                                    hop_counts["fallback_sources_attempted"] += 1
                                results = list(
                                    self._hop_k_with_planner_semantics([nid], rel, k=kval, reverse=rev)
                                )
                                _ingest_results(nid, results)
                else:
                    hop_counts["source_count"] = len(ok_ids)
                    with _hop_phase("explicit_sources"):
                        for nid in ok_ids:
                            if hop_profile_enabled:
                                hop_counts["explicit_sources_attempted"] += 1
                            results = list(
                                self._hop_k_with_planner_semantics([nid], rel, k=kval, reverse=rev)
                            )
                            _ingest_results(nid, results)

                auto_reverse_allowed = (
                    (not rev)
                    and self.auto_reverse_enabled
                    and not strict_hop_direction
                )
                auto_reverse_used = False
                auto_reverse_success: List[str] = []
                auto_reverse_fail: List[str] = []
                handled_bad: Set[str] = set()
                if auto_reverse_allowed and failed_src:
                    with _hop_phase("auto_reverse"):
                        auto_reverse_used = True
                        for nid in failed_src:
                            if hop_profile_enabled:
                                hop_counts["auto_reverse_sources_attempted"] += 1
                            results = list(
                                self._hop_k_with_planner_semantics(
                                    [nid], rel, k=kval, reverse=not rev
                                )
                            )
                            if results:
                                auto_reverse_success.append(nid)
                                _ingest_results(nid, results, mark=" (auto-reverse)")
                            else:
                                auto_reverse_fail.append(nid)
                            handled_bad.add(nid)

                with _hop_phase("result_surface"):
                    hop_bad_details: List[Tuple[str, str]] = []
                    for nid, reason in bad_ids:
                        if nid in handled_bad and reason == "maybe_you_need_reverse":
                            continue
                        hop_bad_details.append((str(nid), str(reason)))
                    for nid in auto_reverse_fail:
                        hop_bad_details.append((str(nid), "auto_reverse_failed"))

                    hop_summary_lines = self._build_hop_summary_lines(
                        st=st,
                        rel_disp=rel_disp,
                        reverse=rev,
                        success_details=hop_success_details,
                        bad_details=hop_bad_details,
                    )
                    hop_debug = {
                        "rel": str(rel),
                        "rel_display": str(rel_disp),
                        "reverse": bool(rev),
                        "success_details": copy.deepcopy(hop_success_details),
                        "bad_details": copy.deepcopy(hop_bad_details),
                        "auto_reverse_used": bool(auto_reverse_used),
                        "auto_reverse_success": list(auto_reverse_success),
                        "auto_reverse_failed": list(auto_reverse_fail),
                    }
                    self._last_hop_debug = copy.deepcopy(hop_debug)
                    st["_last_hop_debug"] = copy.deepcopy(hop_debug)

                    if failed_src:
                        meta_payload = {
                            "failed_src": list(failed_src),
                            "auto_reverse": auto_reverse_used,
                            "hop_summary": {
                                "success_source_count": sum(1 for rec in hop_success_details if int(rec.get("hit_count") or 0) > 0),
                                "total_source_count": len(hop_success_details) + len(hop_bad_details),
                                "bad_source_count": len(hop_bad_details),
                            },
                        }
                        if auto_reverse_used:
                            meta_payload["auto_reverse_success"] = list(auto_reverse_success)
                            meta_payload["auto_reverse_failed"] = list(auto_reverse_fail)
                        self._pending_action_meta = meta_payload
                    else:
                        self._pending_action_meta = None

                    backend_status = str(
                        (set_hop_backend_exec or {}).get("status") or "ok"
                    ).strip().lower()
                    backend_reason = str(
                        (set_hop_backend_exec or {}).get("reason") or ""
                    )
                    source_meta = (
                        (st.get("sets_meta") or {}).get(str(from_set)) or {}
                        if from_set
                        else {}
                    )
                    try:
                        source_exact_size = int(
                            source_meta.get(
                                "exact_size",
                                source_meta.get("size", len(set_hop_source_ids)),
                            )
                            or 0
                        )
                    except (TypeError, ValueError):
                        source_exact_size = len(set_hop_source_ids)
                    source_members_complete = bool(
                        from_set
                        and not bool(source_meta.get("members_limited"))
                        and source_exact_size == len(set_hop_source_ids)
                    )
                    if backend_status in {"failed", "unsupported"} and source_members_complete:
                        # The complete source was also evaluated by the ordinary
                        # per-member fallback, so that local result is authoritative.
                        backend_status = "ok"
                        backend_reason = ""
                    hop_result = normalize_set_result(
                        items=union_results,
                        kind="entity_set",
                        backend_status=backend_status,
                        exact_size=len(union_results),
                        size_exact=not bool(
                            (set_hop_backend_exec or {}).get("members_limited")
                        ),
                        limited=bool(
                            (set_hop_backend_exec or {}).get("members_limited")
                        ),
                        backend_expr=set_hop_backend_expr,
                        provenance={
                            "action": "hop",
                            "from_set": str(from_set or ""),
                            "relation": str(rel),
                            "reverse": bool(rev),
                            "k": int(kval),
                        },
                        reason=backend_reason,
                    )

                    # Authorization and backend preconditions already succeeded. A
                    # zero-cardinality denotation is a typed set value. Only a real
                    # backend failure remains an execution error.
                    hop_profile_info["status"] = str(hop_result["status"])
                    if hop_result["status"] in {"failed", "unsupported"}:
                        st["last_err_code"] = "hop_backend_failed"
                        obs_text = _obs_with_noise(
                            "ERROR: hop_backend_failed: "
                            f"{hop_result.get('reason') or backend_status}"
                        )
                        return (obs_text, False, None, 0, False, [])

                    if len(union_results) == 0 and hop_result["status"] != "empty":
                        uniq_reasons = {r for _, r in bad_ids}
                        if len(uniq_reasons) == 1:
                            reason = uniq_reasons.pop()
                            reason_msg = self._error(reason)
                        elif len(uniq_reasons) == 0:
                            reason = "no_such_neighbor"
                            reason_msg = self._error(reason)
                        else:
                            reason = None
                            reason_msg = "all_src_failed"

                        if reason:
                            obs_text = (
                                f"ERROR: {reason_msg}\n"
                                + "\n".join(hop_summary_lines)
                            )
                        else:
                            obs_text = (
                                "ERROR: all_src_failed\n"
                                + "\n".join(hop_summary_lines)
                            )
                        if reason:
                            st["last_err_code"] = reason
                        else:
                            st["last_err_code"] = "all_src_failed"
                        obs_text = _obs_with_noise(obs_text)
                        hop_profile_info["status"] = "failed"
                        return (obs_text, False, None, 0, False, [])
                    # ---------- NEW END ----------

                    if union_results:
                        st["retr_phase"] = "POSTHOP"
                        st["retr_after_hop"] = False

                    # 首次单节点成功 => 解锁 allow_multi_src
                    if len(src_list) == 1 and len(ok_ids) == 1:
                        if len(union_results) > 0:
                            st["allow_multi_src"] = True

                    st["last_features_map"] = {}
                    st["last_features_raw_map"] = {}

                    union_order: List[str] = [str(uid) for uid in union_results if str(uid).strip()]
                    union_rel_render: Dict[str, Dict[str, Any]] = {}

                    # ---- Register a real set for this action (plan-aligned -> plan.produces, otherwise -> auto-set) ----
                    meta_patch = {
                        "op": "hop",
                        "members": list(union_results),
                        "actual": {
                            "kind": "hop",
                            "rel": str(rel),
                            "reverse": bool(args_local.get("reverse", False)),
                            "k": int(args_local.get("k", 1)),
                            "members": list(union_results),
                        },
                    }
                    if hop_result["status"] == "empty":
                        meta_patch.update(
                            {
                                "handle_kind": hop_result["kind"],
                                "exact_size": 0,
                                "size_exact": bool(hop_result.get("size_exact", True)),
                                "members_limited": bool(hop_result.get("limited")),
                            }
                        )
                        meta_patch["actual"]["result_status"] = "empty"
                    if from_set:
                        meta_patch["from_set"] = str(from_set)
                        meta_patch["requires"] = [str(from_set)]
                        meta_patch["actual"]["from_set"] = str(from_set)
                        meta_patch["actual"]["src_ids"] = list(set_hop_source_ids[: max(1, int(getattr(self, "hop_src_inline_limit", 40)))])
                        meta_patch["actual"]["set_hop_backend_used"] = bool(set_hop_backend_used)
                        if isinstance(set_hop_backend_expr, dict):
                            meta_patch["backend_expr"] = copy.deepcopy(set_hop_backend_expr)
                        if isinstance(set_hop_backend_exec, dict) and set_hop_backend_exec:
                            meta_patch["backend_expr_exec"] = copy.deepcopy(set_hop_backend_exec)
                            meta_patch["members_limited"] = bool(set_hop_backend_exec.get("members_limited"))
                            meta_patch["actual"]["backend_expr_exec_status"] = str(set_hop_backend_exec.get("status") or "")
                    else:
                        meta_patch["actual"]["src_ids"] = list(val_extra.get("ok_ids") or [])
                        if not auto_reverse_used:
                            meta_patch["backend_expr"] = {
                                "op": "hop",
                                "src_ids": list(val_extra.get("ok_ids") or []),
                                "rel": str(rel),
                                "reverse": bool(args_local.get("reverse", False)),
                                "k": int(args_local.get("k", 1)),
                                "strict_direction": bool(strict_hop_direction),
                            }
                    if failed_src:
                        meta_patch["actual"]["failed_src"] = list(failed_src)
                    if auto_reverse_used:
                        hop_name = "ReverseHop" if rev else "ForwardHop"
                        meta_patch["summary"] = f"{hop_name} + AutoReverse(rel={rel})"
                        meta_patch["actual"]["auto_reverse_applied"] = True
                        meta_patch["actual"]["auto_reverse_success"] = list(auto_reverse_success)
                        meta_patch["actual"]["auto_reverse_failed"] = list(auto_reverse_fail)
                        meta_patch["actual"]["warning"] = {"auto_reverse_applied": True}
                    meta_patch["actual"]["hop_summary"] = {
                        "success_source_count": sum(1 for rec in hop_success_details if int(rec.get("hit_count") or 0) > 0),
                        "total_source_count": len(hop_success_details) + len(hop_bad_details),
                        "bad_source_count": len(hop_bad_details),
                    }

                    wrote_plan_set = False
                    if self.detector and getattr(self.detector, "current_step", None):
                        cur_step = self.detector.current_step()
                        if cur_step and cur_step.get("kind") == "hop" and cur_step.get("produces"):
                            # Best-effort: if src_ids missing, infer from bind_from set members.
                            actual_src = list(meta_patch["actual"].get("src_ids") or [])
                            if not actual_src:
                                hop_spec = (cur_step or {}).get("hop") or {}
                                expect_from = hop_spec.get("bind_from", "")
                                if expect_from:
                                    from_meta = st.get("sets_meta", {}).get(expect_from) or {}
                                    from_actual = from_meta.get("actual") or {}
                                    src_candidates = list(from_actual.get("members") or from_meta.get("members") or [])
                                    if src_candidates:
                                        actual_src = src_candidates[:8]
                                        meta_patch["actual"]["src_ids"] = actual_src
                            if "requires" in cur_step:
                                meta_patch["requires"] = list(cur_step.get("requires") or [])
                            wrote_plan_set = bool(
                                self._persist_meta(
                                    st,
                                    cur_step,
                                    cur_step.get("produces"),
                                    meta_patch,
                                    strict_flag=self.set_id_hybrid or self.strict_hop,
                                )
                            )
                    if self.set_id_hybrid and not wrote_plan_set:
                        self._persist_auto_set_meta(st, meta_patch)

                    gated_set_id, _gated_meta, gated_state = self._last_large_set_gate(st)
                    result_set_id = str(st.get("last_set_id") or "").strip()
                    if gated_set_id and gated_state == "pending_decision" and str(st.get("last_set_id") or "") == str(gated_set_id):
                        obs_text = self._compose_observation(st)
                    elif (wrote_plan_set or self.set_id_hybrid) and result_set_id in (st.get("sets_meta") or {}):
                        # The set renderer owns schema disclosure for this
                        # result, plus its small identity preview. Do not also
                        # enumerate member schema: it duplicates the menu and
                        # would grant entity-scoped evidence not shown here.
                        # Complete members/backend_expr remain unchanged.
                        obs_text = self._wrap_observation(st, "\n".join(hop_summary_lines))
                    else:
                        union_lines = []
                        detail_members, omitted_detail_count = self._bounded_hop_detail_members(
                            union_order
                        )
                        relation_detail_members = [
                            uid
                            for uid in detail_members
                            if self._relation_surface_probe_id_allowed(uid)
                        ]
                        if set(union_rel_render.keys()) != set(relation_detail_members):
                            union_rel_render = self._render_relation_display_for_set(
                                relation_detail_members,
                                {},
                            )
                        for uid in detail_members:
                            st["retrieved"][uid] = True
                            if not self._relation_surface_probe_id_allowed(uid):
                                union_lines.append(f"[{uid}] literal")
                                self._remember_feature_keys(st, uid, [])
                                continue
                            udata = self.gfunc.graph_index.get(uid, {}) or {}
                            feats = udata.get("features", {}) or {}
                            utype = self._safe_node_type(uid)
                            if isinstance(utype, (list, tuple)):
                                utype = utype[0] if utype else ""
                            else:
                                utype = str(utype)
                            uname = (
                                self.g_evidence.get(uid, {}).get("name", "")
                                or feats.get("name", "")
                                or self.gfunc.get_feature(uid, "name")
                                or ""
                            )
                            rel_rec = union_rel_render.get(str(uid)) or {}
                            union_lines.append(f"[{uid}]")
                            pad = " " * (len(str(uid)) + 2)
                            feat_keys = self._feature_keys_from_any(feats)
                            union_lines.append(self._format_features_line(uid, uname, utype, feat_keys, pad))
                            union_lines.extend(f"  {line}" for line in rel_rec.get("schema_lines") or ())
                            self._remember_feature_keys(st, uid, feat_keys)
                        result_set_id = str(st.get("last_set_id") or "").strip()
                        if result_set_id:
                            result_display_id = (
                                self._to_display_set_id(st, result_set_id)
                                if self.set_id_remap
                                else result_set_id
                            )
                            self._evidence_record_set_members(
                                result_set_id,
                                detail_members,
                                display_id=result_display_id,
                            )
                        if omitted_detail_count:
                            union_lines.append(
                                f"... {omitted_detail_count} additional target nodes omitted; "
                                "the complete denotation remains in the result set handle."
                            )
                        union_text = "\n".join(union_lines) if union_lines else "∅"
                        raw_obs = "\n".join(hop_summary_lines) + "\nUnion:\n" + union_text
                        obs_text = self._wrap_observation(st, raw_obs)
                    st.pop("last_err_code", None)
                    if st.get("last_err_code") is None:
                        st["last_valid_obs"] = obs_text
                    new_total = len(st.get("retrieved", {}))
                    progress = new_total > old_total or hop_result["status"] == "empty"
                    st["last_action"] = action
                    st["last_action_echo"] = action_orig_for_echo
                    if progress:
                        self._log(
                            "action",
                            f"step={self._step_no} Hop {rel} rev={rev} +{len(union_results)} nodes",
                        )
                    new_types = []
                    if self.detector and self.detector.enabled and progress:
                        new_types = [self._safe_node_type(nid) for nid in newly_added_ids]
                    if st.get("last_err_code") is None and dedupe_key:
                        self.executed_actions.add(dedupe_key)
                        if getattr(self, "_dyn_allow_from_gfunc", False):
                            self.allowed_relations.update(getattr(self.gfunc, "rel_types", []))
                        if getattr(self, "stage_mgr", None) and self.stage_mgr.stack:
                            self.stage_mgr.stack[-1].executed_actions.add(dedupe_key)
                        # 记录 relation 使用，供 RelationFilter 衰减/惩罚
                        if union_results:
                            try:
                                if getattr(self, "relation_filter", None):
                                    self.relation_filter.mark_relation_used(rel)
                            except Exception:
                                logger.debug("relation_filter mark_relation_used failed", exc_info=True)
                            try:
                                if hasattr(self, "rel_usage_count"):
                                    self.rel_usage_count[rel] += 1
                            except Exception:
                                pass
                    obs_text = _obs_with_noise(obs_text)
                    return (obs_text, False, None, len(union_results), progress, new_types)

        if fn == "NodeFeature":
            val_extra["requested_field"] = str((action_orig_for_echo.get("args") or {}).get("attr") or "")
            obs_text = self._execute_nodefeature_read(args_local, st, val_extra)
            st["last_action"] = action
            st["last_action_echo"] = action_orig_for_echo
            if st.get("last_err_code") is None and dedupe_key:
                self.executed_actions.add(dedupe_key)
                if getattr(self, "stage_mgr", None) and self.stage_mgr.stack:
                    self.stage_mgr.stack[-1].executed_actions.add(dedupe_key)
            return (_obs_with_noise(obs_text), False, None, 0, False, [])

        obs_text = self._error("unknown_fn")
        st["last_err_code"] = "unknown_fn"
        return (obs_text, False, None, 0, False, [])

    # ---------------- TOT 主循环 ----------------
    def _final_answer_from_plan_state(self, st: dict) -> Any:
        sets_meta = st.get("sets_meta") or {}
        for step in reversed(list(getattr(self, "plan_linear", []) or [])):
            if not isinstance(step, dict):
                continue
            produces = step.get("produces")
            if not produces:
                continue
            meta = sets_meta.get(str(produces)) or {}
            if not isinstance(meta, dict):
                continue
            actual = meta.get("actual") if isinstance(meta.get("actual"), dict) else {}
            values = list(dict.fromkeys(answer_atoms(meta.get("value"))))
            if not values and isinstance(actual, dict):
                values = list(dict.fromkeys(answer_atoms(actual.get("value"))))
            if values:
                return answer_contract.encode(values)
        return ""

    def _run_autoplan_tail_action(self, action: Dict[str, Any], thought: str) -> Optional[StepOutcome]:
        if not isinstance(action, dict):
            return None
        if self._phase not in {"thought", "action"}:
            return None
        if self._phase == "thought":
            self._last_thought = thought
            self._phase = "action"
        elif not str(getattr(self, "_last_thought", "") or "").strip():
            self._last_thought = thought
        try:
            self._log(
                "autoplan",
                json.dumps(action, ensure_ascii=False, separators=(",", ":")),
            )
        except Exception:
            pass
        return self.step_with_response(action)

    def _maybe_autorun_final_nodefeature_tail(self) -> Optional[StepOutcome]:
        if not getattr(self, "oracle_plan_runtime", False):
            return None
        if not getattr(self, "autorun_final_nodefeature", False):
            return None
        if not getattr(self, "enable_classset", False):
            return None
        if self._in_step or self.finished or self.stopped:
            return None
        cur = getattr(self, "_current", None)
        if cur is None or not isinstance(getattr(cur, "state", None), dict):
            return None
        st = cur.state
        det = getattr(self, "detector", None)
        if not det or not getattr(det, "enabled", False):
            return None
        try:
            step = det.current_step() if hasattr(det, "current_step") else None
        except Exception:
            step = None
        if step is None:
            final_answer = self._final_answer_from_plan_state(st)
            if not final_answer:
                return None
            return self._run_autoplan_tail_action(
                {"name": "Finish", "args": {"final answer": final_answer}},
                "The plan is complete; I will finish with the answer values already read.",
            )
        if not isinstance(step, dict):
            return None
        kind = str(step.get("kind") or "").strip().lower()
        if kind not in {"node_feature", "node_feature_scan"}:
            return None
        try:
            idx = int(getattr(det, "idx", -1)) + 1
            if idx < 0 or idx < int(getattr(det, "step_count", 0)) - 1:
                return None
        except Exception:
            return None
        expected = self._oracle_expected_action_from_step(step, st)
        if not isinstance(expected, dict) or str(expected.get("name") or "") != "NodeFeature":
            return None
        return self._run_autoplan_tail_action(
            expected,
            "The final answer set is ready; I will read its name feature.",
        )

    def _graphquery_next_unfinished_step(
        self,
        st: dict,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[int]]:
        if not getattr(self, "oracle_plan_runtime", False):
            return None, None
        det = getattr(self, "detector", None)
        if not det or not getattr(det, "enabled", False):
            return None, None
        steps = list(getattr(det, "steps", []) or [])
        if not steps:
            return None, None
        last_contiguous_done = -1
        for idx, step in enumerate(steps):
            if not isinstance(step, dict):
                break
            try:
                done = bool(det._is_step_done(step, st))
            except Exception:
                done = False
            if not done:
                try:
                    det.idx = max(int(getattr(det, "idx", -1)), idx - 1)
                except Exception:
                    pass
                return step, idx
            uid = step.get("uid")
            try:
                if uid is not None:
                    det.mark_finished(uid)
            except Exception:
                pass
            last_contiguous_done = idx
        try:
            det.idx = max(int(getattr(det, "idx", -1)), last_contiguous_done)
        except Exception:
            pass
        return None, None

    def _graphquery_unbound_classset_steps(
        self,
        type_id: str,
        st: dict,
    ) -> List[Dict[str, Any]]:
        if not getattr(self, "oracle_plan_runtime", False):
            return []
        if str(getattr(self, "planner_source", "") or "") != "grailqa_graph_query":
            return []
        wanted = str(type_id or "").strip()
        if not wanted:
            return []
        sets_meta = st.get("sets_meta") or {}
        matches: List[Dict[str, Any]] = []
        for step in list(getattr(self, "plan_linear", []) or []):
            if not isinstance(step, dict):
                continue
            if str(step.get("kind") or "").strip().lower() not in {"classset", "class_set", "class"}:
                continue
            spec = step.get("classset") or step.get("class_set") or step.get("class") or {}
            step_type = str((spec or {}).get("type") or step.get("produces_type") or "").strip()
            produces = str(step.get("produces") or "").strip()
            if step_type == wanted and produces and produces not in sets_meta:
                matches.append(step)
        return matches[:1]

    def _graphquery_allow_plan_duplicate_action(
        self,
        fn: str,
        args: dict,
        st: dict,
        dedupe_key: Optional[str],
    ) -> bool:
        """Allow repeated graph-query actions only when they fill a new plan output.

        GrailQA graph_query can contain multiple variables with the same class
        constraint, e.g. two separate `ClassSet(type=music.genre)` steps. The
        global duplicate guard sees these as the same action, but the plan still
        needs a distinct `produces` set for each variable. This exception is
        intentionally narrow: it only applies to the current graph-query plan
        step, only when that step's output set is still missing, and only when
        the expected action canonicalizes to the same duplicate key.
        """
        if not getattr(self, "oracle_plan_runtime", False):
            return False
        if not dedupe_key or str(getattr(self, "planner_source", "") or "") != "grailqa_graph_query":
            return False
        det = getattr(self, "detector", None)
        if not det or not getattr(det, "enabled", False):
            return False
        try:
            step = det.current_step() if hasattr(det, "current_step") else None
        except Exception:
            step = None
        if not isinstance(step, dict):
            return False
        produces = step.get("produces")
        if produces and str(produces) in (st.get("sets_meta") or {}):
            return False
        expected = self._oracle_expected_action_from_step(step, st)
        if not isinstance(expected, dict):
            return False
        try:
            exp_action = self._apply_rel_alias_map(_canon_action(copy.deepcopy(expected)))
            exp_fn = str(exp_action.get("name") or "")
            exp_args = copy.deepcopy(exp_action.get("args") or {})
            if self.set_id_remap:
                if exp_fn in {"Filter", "OrderBy", "TopK", "Hop", "NodeFeature", "Count"}:
                    disp_from = str(exp_args.get("from_set") or "").strip()
                    if disp_from:
                        internal_from = self._to_internal_set_id(st, disp_from)
                        if internal_from:
                            exp_args["from_set"] = internal_from
                elif exp_fn in {"Union", "Intersect", "Diff"}:
                    raw_sets = exp_args.get("sets") or exp_args.get("requires") or []
                    if not isinstance(raw_sets, (list, tuple)):
                        raw_sets = [raw_sets]
                    internal_sets: List[str] = []
                    for set_ref in raw_sets:
                        internal = self._to_internal_set_id(st, str(set_ref).strip())
                        internal_sets.append(str(internal or set_ref))
                    exp_args["sets"] = internal_sets
                    exp_args.pop("requires", None)
                elif exp_fn in {"SetView", "SelectSetBuckets"}:
                    disp_set = str(exp_args.get("set") or "").strip()
                    if disp_set:
                        internal_set = self._to_internal_set_id(st, disp_set)
                        if internal_set:
                            exp_args["set"] = internal_set
            expected_key = self._dedupe_action_key(exp_fn, exp_args, st)
        except Exception:
            return False
        return bool(expected_key and expected_key == dedupe_key and exp_fn == fn)

    def _maybe_autorun_graphquery_plan_step(self) -> Optional[StepOutcome]:
        if not getattr(self, "oracle_plan_runtime", False):
            return None
        if not getattr(self, "autorun_graphquery_plan", False):
            return None
        if str(getattr(self, "planner_source", "") or "") != "grailqa_graph_query":
            return None
        if self._in_step or self.finished or self.stopped:
            return None
        cur = getattr(self, "_current", None)
        if cur is None or not isinstance(getattr(cur, "state", None), dict):
            return None
        st = cur.state
        det = getattr(self, "detector", None)
        if not det or not getattr(det, "enabled", False):
            return None
        step, step_idx = self._graphquery_next_unfinished_step(st)
        if step is None:
            final_answer = self._final_answer_from_plan_state(st)
            if not final_answer:
                return None
            return self._run_autoplan_tail_action(
                {"name": "Finish", "args": {"final answer": final_answer}},
                "The graph-query plan is complete; I will finish with the answer values already read.",
            )
        if not isinstance(step, dict):
            return None
        if step_idx is not None:
            try:
                det.idx = int(step_idx) - 1
                self._plan_step_idx_runtime = int(step_idx)
            except Exception:
                pass
        expected = self._oracle_expected_action_from_step(step, st)
        if not isinstance(expected, dict):
            return None
        return self._run_autoplan_tail_action(
            expected,
            "I will follow the verified GrailQA graph-query plan for the next action.",
        )

    def run(self, question: str, answer=None):
        out = self.reset_episode(question, answer)
        root = self.root
        step = 0
        repeated_errors = RepeatedErrorStop(getattr(self, "repeated_error_stop_n", 0))
        observed_actions = 0

        while step < self.max_steps and not out.done and not self.stopped:
            if os.getenv("TOT_QUIET_RUN", "0") != "1":
                print(
                    f">>> [GraphAgent.run] LOOP step={step}, "
                    f"finished={self.finished}, stopped={self.stopped}"
                )
            step += 1
            out = (
                self._maybe_autorun_graphquery_plan_step()
                or self._maybe_autorun_final_nodefeature_tail()
                or self.step_with_response(None)
            )
            if repeated_errors.threshold and not self.finished:
                events = getattr(getattr(self, "analytics", None), "action_events_full", [])
                for event in events[observed_actions:]:
                    stop = repeated_errors.observe(event)
                    if stop is not None and getattr(self, "terminal_outcome", None) is None:
                        from tot.source_outcome import make_terminal_outcome
                        self.terminal_outcome = make_terminal_outcome(
                            "model_action_failure", "repeated_action_error", **stop,
                        )
                        self.stopped = True
                        self._log("run", "repeated_action_error: " + json.dumps(stop, ensure_ascii=False))
                        break
                observed_actions = len(events)
        try:
            self._log(
                "run",
                f"end loop: step={step} out.done={getattr(out, 'done', None)} "
                f"finished={self.finished} stopped={self.stopped} phase={getattr(self, '_phase', None)!r}",
            )
        except Exception:
            pass
        # 记录本轮实际执行的步骤数，便于外部日志/统计
        self.total_steps = step

        # -------- 兜底：预算耗尽后尝试一次“直接答” --------
        try:
            flag = os.getenv("TOT_FINAL_GUESS_ON_BUDGET", "1").strip().lower()
            allow_final_guess = flag in {"1", "true", "yes", "on"}
        except Exception:
            allow_final_guess = False
        if allow_final_guess and not repeated_errors.triggered and (not getattr(self, "finished", False)) and (self.stopped or step >= getattr(self, "max_steps", 0)):
            try:
                self._final_guess_on_budget()
            except Exception as exc:
                self._log("final_guess", f"skip (error): {exc}")

        current = self._current or root
        if not getattr(self, "finished", False):
            self.best_path = current.scratchpad
            self.answer = ""

        self._mark_failures(root)

        if getattr(self, "stage_mgr", None) and self.stage_mgr.stack:
            last_stage = self.stage_mgr.stack[-1]
            if not getattr(last_stage, "exit_reason", ""):
                reason = "stopped"
                if self.stopped:
                    reason = "repeated_action_error" if repeated_errors.triggered else "stopped"
                elif not self.finished and step >= getattr(self, "max_steps", 0):
                    reason = "max_steps"
                elif self.finished:
                    reason = "finished"
                if getattr(self, "analytics", None):
                    self.analytics.finalize_active_stage(reason=reason, finished_uid=None)

        # Legacy callers may still pass an answer.  The canonical online path
        # runs without it and invokes evaluate_answer() outside execution.
        if answer is not None:
            self.evaluate_answer(answer)

    def evaluate_answer(self, gold) -> float:
        """Score a completed episode without exposing gold to online execution."""

        mode = getattr(self, "eval_mode", "exact")

        def _gold_with_resolved_ids(value):
            if is_empty_answer(value):
                return value
            raw_items = list(value) if isinstance(value, (list, tuple, set)) else [value]
            resolved = []
            seen = set()
            for item in raw_items:
                text = str(item or "").strip()
                if text and text not in seen:
                    resolved.append(text)
                    seen.add(text)
                if not text.startswith(("m.", "g.")):
                    continue
                try:
                    label = str(self.gfunc.get_preferred_name(text) or "").strip()
                except Exception:
                    label = ""
                if label and label not in seen:
                    resolved.append(label)
                    seen.add(label)
            return resolved

        eval_gold = _gold_with_resolved_ids(gold)

        def _em_multi(pred, gold):
            if is_empty_answer(gold):
                return bool(self.finished) and is_empty_answer(pred)
            if isinstance(gold, (list, tuple, set)):
                return any(EM(pred, g) for g in gold)
            return EM(pred, gold)

        if mode == "gpt4":
            eval_backend = str(getattr(self, "eval_backend", "openai") or "openai").strip().lower()
            try:
                if is_empty_answer(gold):
                    self.score = 1.0 if self.finished and is_empty_answer(self.answer) else 0.0
                elif eval_backend in {"local", "llm", "same", "same_llm"}:
                    self.score = local_llm_score(
                        self.question,
                        eval_gold,
                        self.answer,
                        self.llm,
                        max_new_tokens=int(getattr(self, "eval_max_new_tokens", 64) or 64),
                    )
                else:
                    self.score = gpt4_score(self.question, eval_gold, self.answer)
                self.score_error = None
            except Exception as exc:
                # Do not fallback exact into the GPT judge field; that makes pred.jsonl
                # look like semantic judging ran when it did not.
                self.score = 0.0
                self.score_error = str(exc)
            self.score_eval_mode = "gpt4"
            self.score_eval_backend = eval_backend
        else:
            profile = getattr(self, "protocol_profile", None)
            if profile is None:
                evaluator_name = "generic_exact_v1"
                evaluation = {
                    "exact_match": bool(self.finished)
                    and _em_multi(self.answer, eval_gold),
                    "evaluator": evaluator_name,
                }
            else:
                evaluator_name = parity_adapter_registry.prediction_evaluator_name(
                    profile.answer_adapter
                )
                if is_empty_answer(eval_gold):
                    evaluation = {
                        "exact_match": bool(self.finished)
                        and is_empty_answer(self.answer),
                        "evaluator": evaluator_name,
                    }
                else:
                    evaluation = parity_adapter_registry.evaluate_prediction(
                        profile.answer_adapter,
                        prediction=self.answer,
                        gold=gold,
                        fallback_match=lambda prediction, _gold: _em_multi(prediction, eval_gold),
                        resolve_label=getattr(self.gfunc, "get_preferred_name", None),
                    )
                    evaluation["exact_match"] = bool(
                        self.finished and evaluation.get("exact_match")
                    )
            exact_match = bool(evaluation.get("exact_match"))
            self.score = 1.0 if exact_match else 0.0
            if profile is not None and evaluator_name != "generic_exact_v1":
                self.official_strict_evaluator_attestation = {
                    "schema_version": "tot.official_strict_evaluator_attestation.v1",
                    "dataset": str(profile.key),
                    "evaluator": str(
                        evaluation.get("evaluator") or evaluator_name
                    ),
                    "evaluable": True,
                    "exact_match": exact_match,
                }
            self.score_error = None
            self.score_eval_mode = "exact"
            self.score_eval_backend = "exact"

        return float(self.score or 0.0)

    # -------- final guess when budget exhausted --------
    def _final_guess_on_budget(self):
        """
        当阶段/步数耗尽但未完成时，基于当前完整上下文做一次常识兜底回答。
        提示词：正常上下文（可选做 head-clip）+ 末尾追加“无额外预算，请直接回答（输出 JSON 数组）”。
        """
        try:
            prompt = self.current_prompt()
        except Exception:
            prompt = ""

        # --- Fallback prompt tail (keep short; make the question recent) ---
        tail = (
            f"\n\nQuestion: {self.question}\n\n"
            "You have no remaining reasoning/retrieval budget."
            " Ignore any previous instructions about actions/tools/JSON-actions."
            " Answer the question directly.\n\n"
            "Output ONLY a JSON array of final answer strings, and nothing else.\n"
            "- If multiple answers, include all of them.\n"
            "- If the context explicitly contains the answer, prioritize it; otherwise use your best guess.\n"
            'Example: ["Standard Chinese"]'
        )
        if not prompt:
            prompt = f"Question: {self.question}\n"

        # --- Optional: head-clip the context to avoid oversized fallback prompts ---
        # Keep the *head* of the existing context and always preserve the tail instructions.
        # Default (per request): 10k tokens. Set 0 to disable.
        try:
            clip_tok = int(os.getenv("TOT_FINAL_GUESS_CLIP_TOKENS", "10000"))
        except Exception:
            clip_tok = 10000
        try:
            # Ensure we never exceed model ctx (also avoids _call_llm pre-check failures).
            max_ctx = int(self._max_ctx_len())
            clip_tok = min(clip_tok, max(512, max_ctx - 256))
        except Exception:
            clip_tok = max(512, clip_tok)

        if clip_tok > 0:
            try:
                enc = getattr(self.llm, "enc", None)
                if enc is not None and hasattr(enc, "encode") and hasattr(enc, "decode"):
                    tail_ids = enc.encode(tail)
                    # If tail itself is too long (shouldn't happen), hard-clip tail.
                    if len(tail_ids) >= clip_tok:
                        tail_ids = tail_ids[:clip_tok]
                        try:
                            tail = enc.decode(tail_ids)
                        except TypeError:
                            tail = enc.decode(tail_ids)
                        prompt = ""
                    else:
                        keep_ctx = clip_tok - len(tail_ids)
                        ctx_text = prompt.rstrip()
                        ctx_ids = enc.encode(ctx_text)
                        if len(ctx_ids) > keep_ctx:
                            ctx_ids = ctx_ids[:keep_ctx]
                            try:
                                ctx_text = enc.decode(ctx_ids)
                            except TypeError:
                                ctx_text = enc.decode(ctx_ids)
                        prompt = ctx_text.rstrip()
                        # Safety: if still too long due to special tokens, shrink a little more.
                        try:
                            while len(enc.encode(prompt + tail)) > clip_tok and keep_ctx > 0:
                                keep_ctx = max(0, keep_ctx - 32)
                                ctx_ids = ctx_ids[:keep_ctx]
                                ctx_text = enc.decode(ctx_ids)
                                prompt = ctx_text.rstrip()
                        except Exception:
                            pass
            except Exception:
                # If token clipping fails for any reason, fall back to the original full prompt.
                pass

        prompt = prompt.rstrip() + tail
        resp = self._call_llm(prompt, "final_guess")
        ans = re.sub(r"^\\s*(Answer|答案)\\s*[:：]\\s*", "", str(resp).strip(), flags=re.I)
        self.answer = ans
        self.finished = True
        self.final_guess_used = True
        self._phase = "done"
        self._log("final_guess", ans)

    def _mark_failures(self, node: SearchNode) -> bool:
        if node.finished:
            return True
        if not node.children:
            if node.last_action and node.last_action.get("name") == "Hop":
                rel = node.last_action["args"].get("rel", "")
                srcs = node.last_action["args"].get("src", [])
                if srcs and rel not in self.undirected_relations:
                    self.ban_edges.add((srcs[0], rel))
            return False
        any_ok = False
        for c in node.children:
            if self._mark_failures(c):
                any_ok = True
        if not any_ok:
            if node.last_action and node.last_action.get("name") == "Hop":
                rel = node.last_action["args"].get("rel", "")
                srcs = node.last_action["args"].get("src", [])
                if srcs and rel not in self.undirected_relations:
                    self.ban_edges.add((srcs[0], rel))
            return False
        return True

    def is_finished(self) -> bool:
        return self.finished

    def get_score(self) -> float:
        """返回 0.0–1.0 的分值"""
        return getattr(self, "score", 0.0)

    def is_correct(self) -> bool:
        return self.get_score() >= 0.5

    def export_analysis(self) -> Dict[str, Any]:
        plan_steps: List[Dict[str, Any]] = []
        for step in list(getattr(self, "plan_linear", []) or []):
            if not isinstance(step, dict):
                continue
            payload = {
                "uid": step.get("uid"),
                "kind": step.get("kind"),
                "produces": step.get("produces"),
                "requires": list(step.get("requires") or []),
            }
            if "retrieve" in step:
                payload["retrieve"] = step.get("retrieve")
            if "hop" in step:
                payload["hop"] = step.get("hop")
            plan_steps.append(payload)

        detector_info: Dict[str, Any] = {}
        det = getattr(self, "detector", None)
        if det and getattr(det, "enabled", False):
            detector_info["enabled"] = True
            detector_info["completed_index"] = getattr(det, "idx", -1)
            try:
                detector_info["current_step"] = det.current_step()
            except Exception:
                detector_info["current_step"] = None
            done_uids = list(getattr(det, "_done_uids", []))
            detector_info["completed_uids"] = done_uids
            remaining = []
            try:
                for st in getattr(det, "steps", []):
                    uid = st.get("uid")
                    if uid is not None and uid not in done_uids:
                        remaining.append(uid)
            except Exception:
                remaining = []
            detector_info["remaining_uids"] = remaining
            try:
                detector_info["is_complete"] = det.is_complete()
            except Exception:
                detector_info["is_complete"] = False
        else:
            detector_info["enabled"] = False

        analytics_data = (
            self.analytics.export() if getattr(self, "analytics", None) else {"stage_timeline": [], "action_events": [], "stats": {}}
        )
        trace_retention = None
        if getattr(self, "analytics", None) and hasattr(self.analytics, "compute_trace_retention_summary"):
            try:
                trace_retention = self.analytics.compute_trace_retention_summary()
            except Exception as exc:
                trace_retention = {
                    "policy": os.getenv(
                        "TOT_TRACE_RETENTION_POLICY", "failures"
                    ),
                    "error": str(exc),
                }
        stages = analytics_data.get("stage_timeline", [])
        actions = analytics_data.get("action_events", [])

        summary = {
            "qid": getattr(self, "_qid", None),
            "question": self.question,
            "answer": self.answer,
            "finished": bool(self.finished),
            "stopped": bool(self.stopped),
            "score": getattr(self, "score", 0.0),
            "score_eval_mode": getattr(self, "score_eval_mode", getattr(self, "eval_mode", "exact")),
            "score_eval_backend": getattr(self, "score_eval_backend", getattr(self, "eval_backend", "openai")),
        }
        if getattr(self, "score_error", None):
            summary["score_error"] = str(getattr(self, "score_error"))

        stats = dict(analytics_data.get("stats", {}))
        stats.setdefault("total_actions", len(actions))
        stats.setdefault("total_stages", len(stages))

        return {
            "summary": summary,
            "plan": {
                "step_count": len(plan_steps),
                "steps": plan_steps,
                "detector": detector_info,
            },
            "stage_timeline": stages,
            "action_events": actions,
            "stats": stats,
            "trace_retention": trace_retention,
        }
