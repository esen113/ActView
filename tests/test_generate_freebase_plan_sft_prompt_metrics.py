import sys
import types
from pathlib import Path
from types import SimpleNamespace

numpy = types.ModuleType("numpy")
sys.modules.setdefault("numpy", numpy)

langchain = types.ModuleType("langchain")
prompts = types.ModuleType("langchain.prompts")


class _DummyChatPromptTemplate:
    @classmethod
    def from_messages(cls, *args, **kwargs):
        return cls()

    def format(self, *args, **kwargs):
        return ""

    def partial(self, *args, **kwargs):
        return self


prompts.ChatPromptTemplate = _DummyChatPromptTemplate
langchain.prompts = prompts
sys.modules.setdefault("langchain", langchain)
sys.modules.setdefault("langchain.prompts", prompts)

from tot.sft.generate_freebase_plan_sft import PlanRollout
from tot.protocol.evidence import EvidenceFrontier


class _FakeAgent:
    def __init__(self):
        self.thought_mode = "neutral"
        self.thought_include_nonce = False
        self._obs_entries = [
            {
                "step_idx": 1,
                "compressed": False,
                "text": "Observation: one",
                "shown_nodes": {"m.a": {}, "m.b": {}},
                "visible_set_ids": ["S0", "S1"],
            },
            {
                "step_idx": 2,
                "compressed": True,
                "text": "[Observation compressed id=c2]",
                "shown_nodes": {"m.c": {}},
                "visible_set_ids": ["S2"],
            },
        ]

    def _current_state_for_evidence(self):
        return {"sets_meta": {"S0": {}, "S1": {}, "S2": {}}}

    def evidence_frontier(self, *, phase=None, st=None):
        source = {"kind": "observation"}
        return EvidenceFrontier(
            entities={"m.a": source, "m.b": source},
        )

    def _visible_relation_surface_for_node(self, node_id, *, phase=None, st=None):
        if node_id == "m.a":
            return {
                "relation_debug": {
                    "grouping_top_run_log": {
                        "prompt_tokens": 321,
                        "prompt_chars": 2048,
                    }
                }
            }
        if node_id == "m.b":
            return {
                "relation_debug": {
                    "grouping_top_run_log": {
                        "prompt_tokens": 111,
                        "prompt_chars": 900,
                    }
                }
            }
        return {"relation_debug": {}}

    def _render_set_registry(self, st, highlight=None, *, header, compact=True):
        return [header, "S0 := Retrieve | size=1", "S1 := Hop | size=2", "S2 := Union | size=3"]


def test_collect_grouping_prompt_stats_reports_max_and_samples():
    rollout = PlanRollout(
        env=SimpleNamespace(agent=_FakeAgent()),
        question="q",
        qid="qid",
        answer=None,
    )

    stats = rollout._collect_grouping_prompt_stats()

    assert stats["grouping_prompt_tokens"] == 321
    assert stats["grouping_prompt_chars"] == 2048
    assert set(stats["grouping_prompt_nodes_sample"]) == {"m.a", "m.b"}
    assert stats["grouping_prompt_samples"][0]["node_id"] == "m.a"


def test_prompt_too_long_warning_records_state_and_grouping_metrics():
    rollout = PlanRollout(
        env=SimpleNamespace(agent=_FakeAgent()),
        question="q",
        qid="qid",
        answer=None,
    )

    rollout._record_prompt_too_long_warning(
        prompt_text="dummy state",
        stage="after_action",
        step_kind="hop",
        step_index=7,
        tok_cnt=12345,
        max_len=40960,
        err_code="prompt_too_long:precheck",
    )

    evt = rollout.warning_events[-1]
    assert evt["state_prompt_tokens"] == 12345
    assert evt["state_prompt_limit_tokens"] == 40960
    assert evt["grouping_prompt_tokens"] == 321
    assert evt["grouping_prompt_chars"] == 2048


def test_collect_state_prompt_stats_reports_prompt_surface_metrics():
    rollout = PlanRollout(
        env=SimpleNamespace(agent=_FakeAgent()),
        question="q",
        qid="qid",
        answer=None,
    )

    stats = rollout._collect_state_prompt_stats(
        "Observation: a\nCandidates:\n[m.a] node_type=x\nSet Registry (ALL) (ID := creator | size):\nS0 := Retrieve | size=1"
    )

    assert stats["state_prompt_chars"] > 0
    assert stats["state_prompt_lines"] >= 5
    assert stats["state_contains_set_registry_all"] is True
    assert stats["obs_entry_count"] == 2
    assert stats["obs_entry_visible_count"] == 1
    assert stats["obs_entry_compressed_count"] == 1
    assert stats["obs_shown_nodes_total"] == 3
    assert stats["obs_visible_set_ids_total"] == 3
    assert stats["set_registry_entry_count"] == 3


def test_prompt_too_long_warning_dumps_prompt_artifacts(tmp_path):
    rollout = PlanRollout(
        env=SimpleNamespace(agent=_FakeAgent()),
        question="q",
        qid="qid",
        answer=None,
        text_output_dir=Path(tmp_path),
    )

    rollout._record_prompt_too_long_warning(
        prompt_text="Observation: huge\nCandidates:\n[m.a] node_type=x",
        stage="after_action",
        step_kind="hop",
        step_index=3,
        tok_cnt=99999,
        max_len=40960,
        err_code="prompt_too_long:precheck",
    )

    evt = rollout.warning_events[-1]
    assert evt["prompt_dump_path"].endswith("prompt_too_long_step_003_after_action.txt")
    assert evt["prompt_dump_meta_path"].endswith("prompt_too_long_step_003_after_action.meta.json")
    assert Path(evt["prompt_dump_path"]).exists()
    assert Path(evt["prompt_dump_meta_path"]).exists()
