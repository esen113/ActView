import json
from types import SimpleNamespace

from tot.agent.GraphAgent import GraphAgent
from tot.env.graph_agent_env import GraphAgentEnv, _normalize_answer_values
from tot.run import _load_qa_pairs
from tot.sft.generate_freebase_plan_sft import PlanRollout
from tot.planner.plan_actions import plan_step_satisfaction
from tot.protocol.parity import parity_adapter_registry
from tot.protocol.profiles import profile_registry


def test_grailqa_prediction_requires_complete_answer_set_and_accepts_aliases():
    gold = [
        {"answer_type": "Entity", "answer_argument": "m.a", "entity_name": "A"},
        {"answer_type": "Entity", "answer_argument": "m.b", "entity_name": "B"},
    ]
    evaluator = parity_adapter_registry.prediction_evaluator_name("grailqa_denotation")
    assert evaluator == "freebase_complete_denotation_v1"
    evaluate = lambda prediction: parity_adapter_registry.evaluate_prediction(
        "grailqa_denotation", prediction=prediction, gold=gold,
        fallback_match=lambda *_: True,
    )
    assert evaluate(["A", "B"])["exact_match"] is True
    assert evaluate(["m.a", "m.b"])["exact_match"] is True
    assert evaluate(["A"])["exact_match"] is False
    assert evaluate(["A", "B", "C"])["exact_match"] is False


def _rollout(*, answers, state, materialized=None):
    rollout = PlanRollout.__new__(PlanRollout)
    rollout.sample_obj = SimpleNamespace(raw={"answer": answers})
    rollout.backend_exprs = {}
    rollout.sets = {}
    gfunc = SimpleNamespace()
    if materialized is not None:
        gfunc.materialize_backend_expr = lambda expr, sample_limit: {
            "status": "ok" if materialized else "empty",
            "members": list(materialized),
            "members_limited": False,
        }
    agent = SimpleNamespace(
        _current=SimpleNamespace(state=state),
        _plan_answer_agg="",
        gfunc=gfunc,
        _resolve_set_ref_internal=lambda current, ref: ref,
    )
    rollout.agent = agent
    rollout._resolve_ref = lambda ref: ref
    return rollout


def test_grailqa_mid_parity_reads_exact_source_backend_expression():
    rollout = _rollout(
        answers=[
            {"answer_type": "Entity", "answer_argument": "m.a", "entity_name": "A"},
            {"answer_type": "Entity", "answer_argument": "m.b", "entity_name": "B"},
        ],
        state={"sets_meta": {"S0": {"backend_expr": {"op": "ids", "ids": ["m.a", "m.b"]}}}},
        materialized=["m.b", "m.a"],
    )
    plan = [
        {
            "kind": "node_feature_scan",
            "requires": ["S0"],
            "produces": "Ans",
            "node_feature_scan": {"from_set": "S0", "attr": "name"},
        }
    ]

    result = rollout.grailqa_final_parity(plan)

    assert result["passed"] is True
    assert result["kind"] == "mid"
    assert result["actual"]["count"] == 2


def test_grailqa_count_parity_rejects_wrong_runtime_count():
    rollout = _rollout(
        answers=[{"answer_type": "Value", "answer_argument": "5"}],
        state={"last_count_value": 6, "sets_meta": {}},
    )
    rollout.agent._plan_answer_agg = "count"

    result = rollout.grailqa_final_parity([{"kind": "count", "produces": "Ans"}])

    assert result["passed"] is False
    assert result["status"] == "mismatch"
    assert result["missing_sample"] == ["5"]
    assert result["extra_sample"] == ["6"]


def test_grailqa_count_parity_uses_offline_teacher_aggregation():
    rollout = _rollout(
        answers=[{"answer_type": "Value", "answer_argument": "5"}],
        state={"last_count_value": 5, "sets_meta": {}},
    )
    rollout._teacher_answer_agg = "count"
    rollout.agent._plan_answer_agg = ""

    result = rollout.grailqa_final_parity([{"kind": "count", "produces": "Ans"}])

    assert result["passed"] is True
    assert result["kind"] == "count"


def test_grailqa_scalar_entity_label_uses_value_parity_and_final_produced_set():
    rollout = _rollout(
        answers=[{"answer_type": "Entity", "answer_argument": "4", "entity_name": "null"}],
        state={"sets_meta": {"S1": {"backend_expr": {"op": "ids", "ids": ["4"]}}}},
        materialized=["4"],
    )
    plan = [
        {
            "kind": "hop",
            "requires": ["S0"],
            "produces": "S1",
            "hop": {"bind_from": "S0", "rel": "cricket.cricket_player.odi_stumps"},
        }
    ]

    result = rollout.grailqa_final_parity(plan)

    assert result["passed"] is True
    assert result["kind"] == "value"
    assert result["actual"]["sample"] == ["4"]


def test_grailqa_parity_rejects_incomplete_materialized_members():
    rollout = _rollout(
        answers=[{"answer_type": "Entity", "answer_argument": "m.a", "entity_name": "A"}],
        state={
            "sets_meta": {
                "S0": {
                    "members": ["m.a"],
                    "size": 2,
                    "members_limited": True,
                }
            }
        },
    )
    rollout.sets = {"S0": ["m.a"]}
    plan = [
        {
            "kind": "node_feature_scan",
            "requires": ["S0"],
            "produces": "Ans",
            "node_feature_scan": {"from_set": "S0", "attr": "name"},
        }
    ]

    result = rollout.grailqa_final_parity(plan)

    assert result["passed"] is False
    assert result["status"] == "materialized_members_incomplete"


def test_grailqa_null_entity_name_falls_back_to_answer_mid():
    assert _normalize_answer_values(
        [{"answer_type": "Entity", "answer_argument": "m.02l1vmn", "entity_name": "null"}]
    ) == ["m.02l1vmn"]


def test_grailqa_loader_preserves_typed_answer_payload(tmp_path):
    payload = [
        {
            "qid": 1,
            "question": "who?",
            "graph_query": {"nodes": [], "edges": []},
            "s_expression": "(JOIN relation m.anchor)",
            "answer": [
                {
                    "answer_type": "Entity",
                    "answer_argument": "m.answer",
                    "entity_name": "null",
                }
            ],
        }
    ]
    path = tmp_path / "grailqa.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    rows = _load_qa_pairs(
        SimpleNamespace(
            qa_file=str(path),
            path=str(tmp_path),
            sample_size=0,
            sample_seed=42,
            cwq_eval_from_sparql=False,
            kg_backend="freebase_sparql",
            freebase_sparql_url=None,
        )
    )

    assert rows[0]["answer"] == ["m.answer"]
    assert rows[0]["answer_payload"] == payload[0]["answer"]


def test_env_reset_injects_runtime_planner_contract():
    env = GraphAgentEnv.__new__(GraphAgentEnv)
    sample = SimpleNamespace(qid="g1", question="question", answer=["answer"], raw={})
    bundle = {
        "linear": [{"kind": "classset", "produces": "S0"}],
        "resolved_entities": {"m.anchor": "Anchor"},
        "planner_source": "grailqa_graph_query",
        "compiler_status": "executable",
        "runtime_plan_status": "executable",
        "gated_reasons": ["bounded_preview"],
        "plan_validation_issues": [],
        "fallback_provenance": {"kind": "none"},
    }
    env.agent = SimpleNamespace(
        oracle_plan_runtime=True,
        reset_episode=lambda *args, **kwargs: object(),
    )
    env._pick_sample = lambda *args, **kwargs: sample
    env._build_plan_bundle = lambda selected: bundle
    env._last_sql_pipeline_output = None
    env._inject_boot_log = None
    env._map_outcome = lambda outcome: ("observation", 0.0, False, {})

    env.reset(sample_obj=sample)

    assert env.agent.planner_source == "grailqa_graph_query"
    assert env.agent.compiler_status == "executable"
    assert env.agent.runtime_plan_status == "executable"
    assert env.agent.planner_diagnostics == {
        "gated_reasons": ["bounded_preview"],
        "plan_validation_issues": [],
        "fallback_provenance": {"kind": "none"},
    }


def test_raw_mid_training_evidence_requires_exact_visible_name_projection():
    agent = GraphAgent.__new__(GraphAgent)
    state = {
        "sets_meta": {"S0": {"members": ["m.02l1vmn"], "size": 1}},
        "last_action_echo": {
            "name": "NodeFeature",
            "args": {"from_set": "S0", "attr": "name"},
        },
        "last_valid_obs": "NodeFeature results:\n[m.02l1vmn] name: m.02l1vmn",
    }
    agent.evidence_finish_gate = True
    agent.set_id_remap = False
    agent._phase = "action"
    agent._obs_entries = [
        {
            "observation_id": "O9",
            "visible_set_ids": ["S0"],
            "shown_sets": {
                "S0": {
                    "display_id": "S0",
                    "feat_keys": ["name"],
                    "feat_values": {"name": ["m.02l1vmn"]},
                }
            },
        }
    ]
    agent._current_state_for_evidence = lambda: state
    agent._resolve_set_ref_internal = lambda current, ref: ref
    agent._members_of_set = lambda sets_meta, ref: list(sets_meta[ref]["members"])
    agent._label_for = lambda mid: ""

    from tot.protocol.answers import answer_contract
    frontier = agent.evidence_frontier()
    assert answer_contract.authorize("m.02l1vmn", frontier).allowed
    assert answer_contract.authorize("m.not_attested", frontier).reason == "finish_raw_identifier"


def test_grailqa_reuses_classset_handle_prebound_by_equivalent_plan_step():
    step = {
        "uid": "class_1",
        "kind": "classset",
        "produces": "S3",
        "classset": {"type": "music.genre"},
    }
    state = {
        "sets_meta": {
            "S3": {
                "by_step": "class_1",
                "op": "classset",
                "type": "music.genre",
                "actual": {"kind": "classset", "type": "music.genre"},
                "backend_expr": {"op": "class", "type": "music.genre"},
            }
        }
    }
    receipt = plan_step_satisfaction(step, state)
    assert receipt["step_uid"] == "class_1"
    assert receipt["produces"] == "S3"
    assert receipt["backend_expr"] == {"op": "class", "type": "music.genre"}


def test_grailqa_does_not_reuse_classset_without_exact_step_provenance():
    step = {
        "uid": "class_1",
        "kind": "classset",
        "produces": "S3",
        "classset": {"type": "music.genre"},
    }
    state = {
        "sets_meta": {
            "S3": {
                "by_step": "class_0",
                "type": "music.genre",
                "actual": {"kind": "classset", "type": "music.genre"},
                "backend_expr": {"op": "class", "type": "music.genre"},
            }
        }
    }
    assert plan_step_satisfaction(step, state) is None
