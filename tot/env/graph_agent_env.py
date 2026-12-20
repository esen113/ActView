# -*- coding: utf-8 -*-
"""
GraphAgentEnv
-------------

Ultra-thin environment wrapper that exposes GraphAgent's single-step API in the
state/action/reward form expected by the RL sampler. The environment itself does
**not** decide prompts, planners, or Freebase configs; callers create and
configure GraphAgent up front and simply pass it in here. We stick to the same
contract as tot.env.rl_env.TotEnv so existing sampler/train code can drop in.
"""
from __future__ import annotations

import os
import re
import json
import copy
import random
import importlib.util
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
from types import SimpleNamespace

from tot.agent.GraphAgent import GraphAgent, EM
from tot.agent.types import StepOutcome
from tot.planner.plan_adapters import (
    collect_runtime_plan_services,
    compile_profile_plan,
    plan_adapter_registry,
)
from tot.runtime_starting_points import project_runtime_starting_points
from tot.utils.webqsp_parse import webqsp_parse_fields
from tot.protocol.profiles import profile_registry
from tot.protocol.episodes import canonical_source_qid

try:
    from tot.agent.retriever import Retriever as IndexRetriever
except Exception:
    IndexRetriever = None

try:
    from tot.planner.plan_driver_strong import plan_strong_for_question, inject_boot_log
except Exception:
    plan_strong_for_question = None
    inject_boot_log = None

# ------------------------------------------------------------------------------
# Dataset helpers (kept minimal; env does no preprocessing beyond file loading)
# ------------------------------------------------------------------------------

def _one(obj: Any) -> str:
    if obj is None:
        return ""
    if isinstance(obj, (list, tuple, set)):
        return " ".join(str(x) for x in obj)
    return str(obj)


@dataclass
class _Sample:
    qid: str
    question: str
    answer: Union[str, List[str]]
    raw: Dict[str, Any] = field(default_factory=dict)


class _Dataset(Iterable[_Sample]):
    def __init__(self, items: List[_Sample]):
        self.items = list(items)
        self._qid2idx: Dict[str, int] = {it.qid: idx for idx, it in enumerate(self.items)}
        self._ptr = 0

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self):
        for it in self.items:
            yield {
                "question": it.question,
                "answer": it.answer,
                "qid": it.qid,
                "id": it.qid,
            }

    def by_qid(self, qid: str) -> Optional[_Sample]:
        if qid is None:
            return None
        idx = self._qid2idx.get(str(qid))
        return self.items[idx] if idx is not None else None

    def next_epoch(self) -> _Sample:
        if not self.items:
            raise RuntimeError("Dataset is empty.")
        item = self.items[self._ptr]
        self._ptr = (self._ptr + 1) % len(self.items)
        return item

    def random_one(self) -> _Sample:
        if not self.items:
            raise RuntimeError("Dataset is empty.")
        return random.choice(self.items)


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def _extract_sparql_from_parses(obj: Dict[str, Any]) -> Optional[str]:
    parses = obj.get("Parses") or obj.get("parses")
    if not isinstance(parses, list):
        return None
    return webqsp_parse_fields(parses)["sparql"] or None


def _answers_from_parses(obj: Dict[str, Any]) -> List[str]:
    parses = obj.get("Parses") or obj.get("parses")
    if not isinstance(parses, list):
        return []
    answers: List[str] = []
    for parse in parses:
        if not isinstance(parse, dict):
            continue
        parse_answers = parse.get("Answers") or parse.get("answers")
        if not isinstance(parse_answers, list):
            continue
        for ans in parse_answers:
            if isinstance(ans, dict):
                for key in ("AnswerArgument", "EntityName", "EntityMid", "TopicEntityMid"):
                    val = ans.get(key)
                    if isinstance(val, str) and val.strip():
                        answers.append(val.strip())
                        break
            elif isinstance(ans, str) and ans.strip():
                answers.append(ans.strip())
    return answers


def _normalize_freebase_sparql(sparql: Any) -> str:
    if not sparql:
        return ""
    s = str(sparql)
    s = re.sub(
        r"PREFIX\s+:\s*<http://rdf\.freebase\.com/ns/>",
        "PREFIX ns: <http://rdf.freebase.com/ns/>",
        s,
        flags=re.I,
    )
    s = re.sub(r"(\s):([A-Za-z0-9_.\-]+)", r"\1ns:\2", s)

    vals: Dict[str, str] = {}
    for m in re.finditer(
        r"VALUES\s+(\?\w+)\s*\{\s*ns:((?:m|g)\.[0-9A-Za-z_\-]+)\s*\}",
        s,
        flags=re.I,
    ):
        vals[m.group(1)] = f"ns:{m.group(2)}"
    if vals:
        s = re.sub(
            r"^\s*VALUES\s+\?\w+\s*\{\s*ns:(?:m|g)\.[0-9A-Za-z_\-]+\s*\}\s*$",
            "",
            s,
            flags=re.I | re.M,
        )
        for var, const in vals.items():
            s = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(var)}(?![A-Za-z0-9_])", const, s)
    return s


def _normalize_sparql_for_backend(sparql: Any, *, backend: Optional[str] = None) -> str:
    if not sparql:
        return ""
    backend_norm = str(backend or "").strip().lower()
    if backend_norm == "wikidata_sparql":
        return str(sparql).strip()
    return _normalize_freebase_sparql(sparql)


def _normalize_answer_values(answer_raw: Any) -> Union[str, List[str]]:
    if answer_raw is None:
        return []
    if isinstance(answer_raw, (list, tuple, set)):
        vals: List[str] = []
        for item in answer_raw:
            if isinstance(item, dict):
                val = ""
                for key in ("entity_name", "EntityName", "answer", "value", "text"):
                    candidate = str(item.get(key) or "").strip()
                    if candidate and candidate.lower() not in {"null", "none", "n/a", "nan"}:
                        val = candidate
                        break
                if not val:
                    val = item.get("answer_argument") or item.get("AnswerArgument") or ""
            else:
                val = item
            val_s = str(val).strip()
            if val_s:
                vals.append(val_s)
        return vals
    return str(answer_raw).strip()


def _coerce_sample(obj: Dict[str, Any], *, backend: Optional[str] = None) -> Optional[_Sample]:
    question = _one(
        obj.get("question")
        or obj.get("query")
        or obj.get("q")
        or obj.get("RawQuestion")
        or obj.get("rawQuestion")
        or obj.get("question_text")
        or obj.get("utterance")
        or obj.get("machine_question")
        or obj.get("webqsp_question")
        or obj.get("paraphrased_question")
        or obj.get("NNQT_question")
    )
    answer_raw = obj.get("answer")
    if answer_raw is None:
        answer_raw = obj.get("answers") or obj.get("a")
    if answer_raw is None:
        from_parses = _answers_from_parses(obj)
        if from_parses:
            answer_raw = from_parses

    if question.strip() == "":
        return None
    gold = _normalize_answer_values(answer_raw)
    normalized = dict(obj)
    if not normalized.get("sparql"):
        sparql = (
            obj.get("sparql_wikidata")
            or obj.get("sparql_query")
            or obj.get("SparqlQuery")
            or obj.get("SPARQLQuery")
            or _extract_sparql_from_parses(obj)
        )
        if sparql:
            normalized["sparql"] = _normalize_sparql_for_backend(sparql, backend=backend)

    qid = canonical_source_qid(
        obj,
        question=question,
        normalized_row=normalized,
    )
    return _Sample(qid=qid, question=question, answer=gold, raw=normalized)


def _load_dataset(data_dir: Optional[str], dataset_name: Optional[str], *, backend: Optional[str] = None) -> _Dataset:
    if not data_dir:
        raise RuntimeError("data_dir is required to load dataset files.")
    tried: List[str] = []

    names = []
    if dataset_name:
        names.append(f"{dataset_name}.jsonl")
        names.append(f"{dataset_name}.json")
        if str(dataset_name).lower() == "grailqa":
            names.append(os.path.join("GrailQA_v1.0", "grailqa_v1.0_train.json"))
            names.append(os.path.join("GrailQA_v1.0", "grailqa_v1.0_dev.json"))
        if str(dataset_name).lower() in {"lcquad2", "lc-quad2", "lcquad"}:
            names.append("train.json")
            names.append("test.json")
            names.append("lcquad2_train.json")
            names.append("LC-QuAD_2_train.json")
    names.append("train.jsonl")
    names.append("train.json")
    names.append("data.jsonl")
    names.append("data.json")

    for fname in names:
        path = os.path.join(data_dir, fname)
        if not os.path.isfile(path):
            continue
        tried.append(path)
        try:
            if path.endswith(".jsonl"):
                rows = _read_jsonl(path)
            else:
                data = json.load(open(path, "r", encoding="utf-8"))
                if isinstance(data, dict):
                    rows = (
                        data.get("data")
                        or data.get("Data")
                        or data.get("questions")
                        or data.get("Questions")
                    )
                else:
                    rows = data
                if not isinstance(rows, list):
                    continue
            items = []
            for row in rows:
                if not isinstance(row, dict):
                    continue
                sample = _coerce_sample(row, backend=backend)
                if sample:
                    items.append(sample)
            if items:
                return _Dataset(items)
        except Exception:
            continue

    raise FileNotFoundError(f"Failed to load dataset. Tried: {tried}")


# ------------------------------------------------------------------------------
# Environment wrapper
# ------------------------------------------------------------------------------

class GraphAgentEnv:
    """
    Thin step-wise adapter around GraphAgent.

    Core responsibilities:
      • Manage question sampling if dataset is provided.
      • Delegate reset/step to GraphAgent and adapt StepOutcome into PPO sampler format.
      • Do NOT alter planner/prompt/model behaviour; that belongs to the caller.
    """

    def __init__(
        self,
        agent: GraphAgent,
        *,
        stage_reward: float = 0.25,
        final_success_reward: float = 1.0,
        dataset: Optional[Iterable[Dict[str, Any]]] = None,
        dataset_name: Optional[str] = None,
        data_dir: Optional[str] = None,
    ) -> None:
        self.agent = agent
        self.stage_reward = float(stage_reward)
        self.final_success_reward = float(final_success_reward)

        if data_dir is None and dataset_name:
            base_dir = os.path.dirname(os.path.dirname(__file__))
            data_dir = os.path.join(base_dir, "data", dataset_name)

        agent_args = getattr(self.agent, "args", SimpleNamespace())
        backend = str(getattr(agent_args, "kg_backend", "json") or "json").lower()
        profile_name = str(
            dataset_name or getattr(agent_args, "dataset", "") or ""
        ).strip()
        self.protocol_profile = (
            profile_registry.resolve(profile_name, backend=backend)
            if backend in {"freebase_sparql", "wikidata_sparql", "kqapro"}
            else None
        )
        agent_profile = getattr(self.agent, "protocol_profile", None)
        if (
            agent_profile is not None
            and self.protocol_profile is not None
            and agent_profile.digest() != self.protocol_profile.digest()
        ):
            raise ValueError(
                "protocol_profile_mismatch:"
                f"{agent_profile.key}:{self.protocol_profile.key}"
            )
        if agent_profile is None and self.protocol_profile is not None:
            self.agent.protocol_profile = self.protocol_profile

        if dataset is not None:
            items = []
            for obj in dataset:
                if not isinstance(obj, dict):
                    continue
                sample = _coerce_sample(obj, backend=backend)
                if sample:
                    items.append(sample)
            self.dataset = _Dataset(items)
        elif data_dir:
            self.dataset = _load_dataset(data_dir, dataset_name, backend=backend)
        else:
            self.dataset = _Dataset([])  # empty; caller must provide question manually

        self.dataset_name = dataset_name
        self.data_dir = data_dir

        # Optional retriever hookup (mirrors tot.env.rl_env behaviour)
        if (
            IndexRetriever is not None
            and getattr(self.agent, "retriever", None) is None
            and not getattr(getattr(self.agent, "starting_point_policy", None), "query_retrieval", False)
            and self.data_dir
        ):
            index_dir = os.path.join(self.data_dir, "index")
            if os.path.isdir(index_dir):
                try:
                    retriever = IndexRetriever(index_dir=index_dir, graph=self.agent.graph)
                    if hasattr(self.agent, "set_retriever"):
                        self.agent.set_retriever(retriever)
                    else:
                        self.agent.retriever = retriever
                except Exception:
                    pass

        # Planner support (keep parity with run.py when resources allow)
        self._plan_strong = plan_strong_for_question
        self._inject_boot_log = inject_boot_log
        self._planner_backend = backend
        self._planner_max_combo = int(getattr(agent_args, "max_combo", 4048))
        self._planner_max_hops = int(getattr(agent_args, "max_hops", 8))
        # Tests may inject one compiler explicitly. Production source/compiler
        # selection belongs exclusively to PlanAdapterRegistry.
        self._plan_compiler_override = None
        self._strong_planner_available = bool(self._plan_strong and self._inject_boot_log)
        self._allow_strong_planner_fallback = str(
            os.getenv("TOT_PLAN_ALLOW_STRONG_FALLBACK", "0") or "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._planner_enabled = bool(
            self.protocol_profile is not None
            and self.protocol_profile.plan_adapter in plan_adapter_registry.keys()
        ) or self._strong_planner_available
        self._graph_cfg = None
        if self._strong_planner_available:
            try:
                self._graph_cfg = self._load_graph_cfg(agent_args)
            except Exception:
                self._graph_cfg = None
            if self._graph_cfg is None:
                self._strong_planner_available = False
        if not self._strong_planner_available:
            self._graph_cfg = None
        self._planner_enabled = bool(
            self.protocol_profile is not None
            and self.protocol_profile.plan_adapter in plan_adapter_registry.keys()
        ) or self._strong_planner_available
        self._last_sql_pipeline_output = None
        self._last_plan_bundle = None

        self.cur_question: str = ""
        self.cur_answer: Union[str, List[str]] = ""
        self.cur_qid: Optional[str] = None

        self._last_obs: str = ""
        self._last_info: Dict[str, Any] = {}
        self._last_done: bool = False

    # ------------------------------------------------------------------ #
    # Public episode helpers
    # ------------------------------------------------------------------ #
    @property
    def obs(self) -> str:
        return self._last_obs

    @property
    def info(self) -> Dict[str, Any]:
        return dict(self._last_info)

    @property
    def done(self) -> bool:
        return bool(self._last_done)

    # ------------------------------------------------------------------ #
    # Sampling utilities
    # ------------------------------------------------------------------ #
    def _pick_sample(
        self,
        sample_obj: Optional[Any],
        question: Optional[str],
        answer: Optional[Union[str, List[str]]],
        qid: Optional[str],
        sample: str,
    ) -> _Sample:
        if sample_obj is not None:
            if isinstance(sample_obj, _Sample):
                return sample_obj
            if isinstance(sample_obj, dict):
                coerced = _coerce_sample(sample_obj)
                if coerced is not None:
                    return coerced
            if all(hasattr(sample_obj, attr) for attr in ("qid", "question", "answer", "raw")):
                return _Sample(
                    qid=str(getattr(sample_obj, "qid")),
                    question=str(getattr(sample_obj, "question")),
                    answer=getattr(sample_obj, "answer"),
                    raw=dict(getattr(sample_obj, "raw") or {}),
                )
        if question is not None:
            gold = answer if answer is not None else ""
            sid = str(qid) if qid is not None else "external"
            raw_obj: Dict[str, Any] = {
                "question": question,
                "answer": answer,
                "qid": qid,
            }
            return _Sample(qid=sid, question=str(question), answer=gold, raw=raw_obj)

        if not len(self.dataset):
            raise RuntimeError("Dataset is empty; provide question/answer explicitly.")

        mode = str(sample or "epoch").lower()
        if qid:
            found = self.dataset.by_qid(str(qid))
            if found:
                return found
        if mode in {"epoch", "sequence"}:
            return self.dataset.next_epoch()
        if mode == "random":
            return self.dataset.random_one()
        fallback = self.dataset.by_qid(mode)
        return fallback if fallback is not None else self.dataset.next_epoch()

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def _install_plan_view(
        self,
        plan_bundle: Optional[Dict[str, Any]],
        sample_raw: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Install only the plan state allowed by the runtime contract.

        The environment keeps ``_last_plan_bundle`` as the offline teacher's
        annotation.  Online execution receives only the public starting-point
        projection, matching ``tot.run``; oracle replay retains the legacy
        full-plan view.
        """

        bundle = plan_bundle or {}
        starting_points = project_runtime_starting_points(
            bundle, sample_raw, policy=getattr(self.agent, "starting_point_policy", None))
        setattr(self.agent, "runtime_starting_points", starting_points)

        oracle_runtime = bool(getattr(self.agent, "oracle_plan_runtime", False))
        if oracle_runtime:
            setattr(self.agent, "plan_linear", list(bundle.get("linear", []) or []))
            setattr(
                self.agent,
                "entity_hint",
                dict(bundle.get("resolved_entities", {}) or {}),
            )
            setattr(
                self.agent,
                "planner_source",
                str(bundle.get("planner_source") or bundle.get("planner") or ""),
            )
            setattr(
                self.agent,
                "runtime_plan_status",
                str(
                    bundle.get("runtime_plan_status")
                    or bundle.get("compiler_status")
                    or "executable"
                ),
            )
            setattr(
                self.agent,
                "planner_diagnostics",
                {
                    "gated_reasons": list(bundle.get("gated_reasons") or []),
                    "plan_validation_issues": list(
                        bundle.get("plan_validation_issues") or []
                    ),
                    "fallback_provenance": bundle.get("fallback_provenance"),
                },
            )
            setattr(self.agent, "_plan_answer_agg", bundle.get("answer_agg"))
            setattr(self.agent, "_plan_answer_agg_var", bundle.get("answer_agg_var"))
            setattr(
                self.agent,
                "_plan_gated_reasons",
                list(bundle.get("gated_reasons") or []),
            )
            reset_bundle: Optional[Dict[str, Any]] = plan_bundle
        else:
            setattr(self.agent, "plan_linear", [])
            setattr(
                self.agent,
                "entity_hint",
                {
                    str(row.get("keyword") or row.get("id")): str(row.get("id"))
                    for row in starting_points.get("anchors", [])
                    if isinstance(row, dict) and row.get("id")
                },
            )
            setattr(self.agent, "planner_source", "online_oracle_free")
            setattr(self.agent, "runtime_plan_status", "online_oracle_free")
            setattr(self.agent, "planner_diagnostics", {})
            setattr(self.agent, "_plan_answer_agg", None)
            setattr(self.agent, "_plan_answer_agg_var", None)
            setattr(self.agent, "_plan_gated_reasons", [])
            reset_bundle = None

        setattr(
            self.agent,
            "compiler_status",
            str(bundle.get("compiler_status") or "executable"),
        )
        setattr(
            self.agent,
            "anchor_pool",
            [
                str(row.get("id"))
                for row in starting_points.get("anchors", [])
                if isinstance(row, dict) and row.get("id")
            ],
        )
        return reset_bundle

    def reset(
        self,
        *,
        sample_obj: Optional[Any] = None,
        question: Optional[str] = None,
        answer: Optional[Union[str, List[str]]] = None,
        qid: Optional[str] = None,
        sample: str = "epoch",
    ) -> Tuple[str, float, bool, Dict[str, Any]]:
        """
        Start a new episode. If question/answer not provided, sample from dataset.
        """
        s = self._pick_sample(sample_obj, question, answer, qid, sample)
        self.cur_question = s.question
        self.cur_answer = s.answer
        self.cur_qid = str(s.qid)

        try:
            setattr(self.agent, "_qid", self.cur_qid)
        except Exception:
            pass

        plan_bundle = self._build_plan_bundle(s)
        reset_plan_bundle = self._install_plan_view(
            plan_bundle,
            s.raw if isinstance(s.raw, dict) else {},
        )
        if hasattr(self.agent, "_planner_injected"):
            try:
                delattr(self.agent, "_planner_injected")
            except Exception:
                pass
        if plan_bundle and bool(getattr(self.agent, "oracle_plan_runtime", False)):
            try:
                if self._last_sql_pipeline_output is not None:
                    self._inject_sql_linear_boot_log(
                        qid=self.cur_qid,
                        question=self.cur_question,
                        bundle=plan_bundle,
                        pipeline_output=self._last_sql_pipeline_output,
                    )
                    setattr(self.agent, "_planner_injected", True)
                elif self._inject_boot_log:
                    self._inject_boot_log(
                        agent=self.agent,
                        qid=self.cur_qid,
                        question=self.cur_question,
                        bundle=plan_bundle,
                        extra={
                            "max_combo": self._planner_max_combo,
                            "max_hops": self._planner_max_hops,
                        },
                    )
                    setattr(self.agent, "_planner_injected", True)
            except Exception:
                pass

        outcome = self.agent.reset_episode(
            self.cur_question,
            None,
            plan_bundle=reset_plan_bundle,
        )
        obs, reward, done, info = self._map_outcome(outcome)
        reward = 0.0  # first observation carries zero reward

        self._last_obs, self._last_info, self._last_done = obs, dict(info), bool(done)
        return obs, float(reward), bool(done), dict(info)

    def step(
        self,
        response: Union[str, Dict[str, Any], None],
    ) -> Tuple[str, float, bool, Dict[str, Any]]:
        outcome = self.agent.step_with_response(response)
        obs, reward, done, info = self._map_outcome(outcome)

        self._last_obs, self._last_info, self._last_done = obs, dict(info), bool(done)
        return obs, float(reward), bool(done), dict(info)

    # ------------------------------------------------------------------ #
    # Outcome mapping
    # ------------------------------------------------------------------ #
    def _final_success(self, outcome: StepOutcome) -> bool:
        gold = self.cur_answer
        try:
            if isinstance(gold, (list, tuple, set)):
                return any(EM(outcome.answer, g) for g in gold)
            return EM(outcome.answer, gold)
        except Exception:
            return False

    def _map_outcome(self, outcome: StepOutcome) -> Tuple[str, float, bool, Dict[str, Any]]:
        obs = outcome.prompt or ""

        reward = self.stage_reward if bool(outcome.progress) else 0.0
        if bool(outcome.done) and outcome.answer and self._final_success(outcome):
            reward += self.final_success_reward

        last_action_reward = 0.0
        if (
            str(outcome.phase_before) == "action"
            and bool(outcome.progress)
            and not bool(outcome.done)
            and outcome.err_code is None
        ):
            last_action_reward = reward

        info: Dict[str, Any] = dict(outcome.info or {})
        info.setdefault("dataset_qid", self.cur_qid)
        info.setdefault("last_action_json", info.get("last_action"))
        info["phase"] = outcome.phase_after
        info["phase_after"] = outcome.phase_after
        info["phase_before"] = outcome.phase_before
        info["err_code"] = outcome.err_code
        info["last_action_reward"] = float(last_action_reward)
        info["stage_index"] = outcome.stage_idx_after
        info["stage_index_before"] = outcome.stage_idx_before
        info["branch_idx"] = outcome.branch_idx
        info["budget_current"] = outcome.budget_current
        info["finished"] = bool(outcome.done)
        info["done_after"] = bool(outcome.done)
        info["last_observation"] = outcome.observation or info.get("last_observation", "")
        info.setdefault("mirrored_reward_for_last_thought", 0.0)

        if bool(outcome.done):
            info["score"] = 1.0 if self._final_success(outcome) else 0.0

        return obs, float(reward), bool(outcome.done), info

    # ------------------------------------------------------------------ #
    # Planner helpers
    # ------------------------------------------------------------------ #
    def _debug_log(self, text: str) -> None:
        try:
            self.agent.debug_log.append(text)
        except Exception:
            pass

    def _inject_sql_linear_boot_log(
        self,
        *,
        qid: str,
        question: str,
        bundle: Dict[str, Any],
        pipeline_output: Any,
    ) -> None:
        if pipeline_output is None:
            return
        summary = [
            "=== [BOOT/INJECT] Planner Snapshot (SQL2Linear) ===",
            f"[INJECT] qid={qid}",
            f"[INJECT] question={question}",
            f"[INJECT] plan_linear.len={len(bundle.get('linear') or [])}",
        ]
        reasons = bundle.get("gated_reasons") or []
        if reasons:
            summary.append(f"[INJECT] gated_reasons={reasons}")
        ans_agg = bundle.get("answer_agg")
        if ans_agg:
            summary.append(f"[INJECT] answer_agg={ans_agg} var={bundle.get('answer_agg_var')}")
        for line in summary:
            self._debug_log(line)

        native_text = (getattr(pipeline_output, "L2_native_plan_text", "") or "").strip()
        if native_text:
            self._debug_log("[INJECT] native_plan:\n" + native_text)
        visible_text = (getattr(pipeline_output, "plan_text", "") or "").strip()
        if visible_text:
            tail = "" if visible_text.endswith("\n") else "\n"
            self._debug_log("[INJECT] visible_plan:\n" + visible_text + tail)

    def _load_graph_cfg(self, agent_args: Any):
        backend = self._planner_backend
        data_path = getattr(agent_args, "path", self.data_dir)
        if backend == "freebase_sparql":
            gfunc = getattr(self.agent, "gfunc", None)
            reverse_map = getattr(gfunc, "reverse_map", {}) if gfunc else {}
            reverse_map = reverse_map or {}
            undirected = set(reverse_map.keys())
            type_vocab: set = set()
            if gfunc:
                for attr in ("type_vocab", "types", "type_vocabulary"):
                    tv = getattr(gfunc, attr, None)
                    if tv:
                        try:
                            type_vocab = set(tv)
                            if type_vocab:
                                break
                        except Exception:
                            type_vocab = set()
            if not type_vocab and isinstance(reverse_map, dict):
                for val in reverse_map.values():
                    if isinstance(val, (tuple, list)) and len(val) >= 2:
                        src_type, dst_type = val[0], val[1]
                        if isinstance(src_type, str):
                            type_vocab.add(src_type)
                        if isinstance(dst_type, str):
                            type_vocab.add(dst_type)
                    elif isinstance(val, dict):
                        for key in ("domain", "range", "src", "dst", "source_type", "target_type"):
                            t = val.get(key)
                            if isinstance(t, str):
                                type_vocab.add(t)
            return SimpleNamespace(
                NODE_TYPES=type_vocab,
                TYPE_CONSTRAINTS={},
                REVERSE_MAP=reverse_map,
                UNDIRECTED_RELATIONS=undirected,
                AUTO_REVERSE_SOURCE="reverse_map",
                AUTO_REVERSE_ENABLED=True,
                NODETYPE_KEYWORDS=set(),
                FEATURE_NODE_TYPES=set(),
            )

        if not data_path:
            return None
        cfg_path = os.path.join(data_path, "graph_config.py")
        if not os.path.isfile(cfg_path):
            return None
        spec = importlib.util.spec_from_file_location("graph_config", cfg_path)
        module = importlib.util.module_from_spec(spec)
        loader = getattr(spec, "loader", None)
        if loader is None:
            return None
        loader.exec_module(module)  # type: ignore[attr-defined]
        return module

    def _build_plan_bundle(self, sample: _Sample) -> Optional[Dict[str, Any]]:
        if not self._planner_enabled:
            return None

        question = (sample.question or "").strip()
        if not question:
            return None

        print(
            f"[planner-debug] qid={sample.qid} enabled={self._planner_enabled} backend={self._planner_backend}",
            flush=True,
        )

        bundle: Optional[Dict[str, Any]] = None
        raw = sample.raw or {}
        self._last_sql_pipeline_output = None
        self._last_plan_bundle = None

        if self.protocol_profile is not None:
            try:
                services = collect_runtime_plan_services(
                    self.agent,
                    backend_snapshot_hash=str(
                        os.getenv("TOT_FREEBASE_SNAPSHOT_HASH", "") or ""
                    ),
                )
                typed_bundle, pipeline_output = compile_profile_plan(
                    self.protocol_profile,
                    raw=raw,
                    question=question,
                    qid=str(sample.qid),
                    compiler=self._plan_compiler_override,
                    **services,
                )
                self._last_sql_pipeline_output = pipeline_output
                bundle = typed_bundle.to_dict()
                self._last_plan_bundle = copy.deepcopy(bundle)
                return bundle
            except Exception:
                traceback.print_exc()
                bundle = None
                if not self._allow_strong_planner_fallback:
                    return None
        if (
            (bundle is None)
            and self._strong_planner_available
            and self._plan_strong is not None
            and self._graph_cfg is not None
        ):
            try:
                bundle = self._plan_strong(
                    question=question,
                    agent=self.agent,
                    graph_cfg=self._graph_cfg,
                    max_combo=self._planner_max_combo,
                    max_hops=self._planner_max_hops,
                    temperature=getattr(self.agent, "temperature", None),
                )
            except Exception:
                traceback.print_exc()
                bundle = None

        return bundle
