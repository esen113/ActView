import copy
from collections import defaultdict
from types import SimpleNamespace

import pytest

from tests.test_bounded_feature_reads import runtime_agent
from tests.test_schema_evidence_v2 import surface
from tests.test_schema_graphagent_v2 import agent_state, _publish_set
from tests.test_sft_schema_transitions_v2 import _dynamic_step, _rollout
from tot.agent.GraphAgent import GraphAgent
from tot.agent.fb_graph_funcs import FBGraphFuncs
from tot.agent.stage_detector import _evaluate_meta
from tot.protocol.evidence import (
    EvidenceFrontierBuilder,
    grounding_atoms_match,
    schema_frontier_observation,
)
from tot.protocol.intents import FeatureReference, FilterIntent
from tot.protocol.profiles import profile_registry
from tot.sft.generate_freebase_plan_sft import PlanRollout


def _evidence_agent(*, hidden_probe=False, shown_sets=None):
    agent = GraphAgent.__new__(GraphAgent)
    agent.set_id_remap = False
    agent.set_registry_all_in_prompt = False
    agent.hidden_setop_probe_enabled = bool(hidden_probe)
    agent._obs_entries = [
        {
            "step_idx": 1,
            "text": "Observation: set evidence",
            "raw": "Observation: set evidence",
            "compressed": False,
            "compressed_id": None,
            "shown_nodes": {},
            "shown_sets": shown_sets or {},
            "visible_set_ids": ["S0"],
        }
    ]
    agent._collect_visible_set_ids_for_observation = lambda _st: {"S0"}
    agent._members_of_set = lambda sets_meta, set_id: list(
        (sets_meta.get(set_id) or {}).get("members") or []
    )
    return agent


def test_feature_renderer_attests_identity_without_reading_arbitrary_values():
    agent = GraphAgent.__new__(GraphAgent)
    agent._pending_step_evidence = {"shown_nodes": {}, "shown_sets": {}}
    agent._value_keys_list = {"person": ["name", "birth_year"]}
    agent._value_keys_set = {"person": {"name", "birth_year"}}
    agent.g_evidence = {}
    def forbidden(*args, **kwargs):
        raise AssertionError("identity rendering must not read feature values")

    agent.gfunc = SimpleNamespace(get_feature=forbidden)

    text = agent._format_features_line(
        "m.alice",
        "Alice",
        "person",
        ["birth_year", "name", "secret"],
        "",
    )
    frontier = EvidenceFrontierBuilder.from_observation_records(
        entries=[
            {
                "step_idx": 1,
                "shown_nodes": agent._pending_step_evidence["shown_nodes"],
            }
        ]
    )

    assert text == 'identity=[name:"Alice", node_type:"person"]'
    assert "Alice" in frontier.values["entity:m.alice"]["name"]
    assert "birth_year" not in frontier.fields["entity:m.alice"]
    assert "secret" not in frontier.fields["entity:m.alice"]
    assert "birth_year" not in frontier.values["entity:m.alice"]
    assert "secret" not in frontier.values["entity:m.alice"]
    assert not frontier.schema_frontiers


def test_sample_metadata_does_not_grant_evidence_until_rendered():
    agent = GraphAgent.__new__(GraphAgent)
    agent._pending_step_evidence = {"shown_nodes": {}, "shown_sets": {}}
    agent.g_evidence = {}
    agent.gfunc = SimpleNamespace(
        graph_index={"m.alice": {"features": {"name": "Alice"}}},
        get_feature=lambda node_id, key: "Alice" if key == "name" else None,
    )
    agent._label_for = lambda _node_id: "Alice"
    agent._safe_node_type = lambda _node_id: "person"

    lines = agent._sample_member_lines(["m.alice"])
    assert lines == ['[m.alice] type=person name="Alice"']
    assert agent._pending_step_evidence["shown_nodes"] == {}

    agent._sample_member_lines(["m.alice"], record_evidence=True)
    record = agent._pending_step_evidence["shown_nodes"]["m.alice"]
    assert record["node_type"] == "person"
    assert record["feat_values"]["name"] == {"Alice"}


@pytest.mark.parametrize("dataset", ["cwq", "webqsp", "grailqa", "kqapro"])
def test_constant_filter_and_orderby_use_schema_without_value_reads(agent_state, dataset):
    agent, state = agent_state
    agent.protocol_profile = profile_registry.resolve(dataset)
    _publish_set(agent, state, "Ssmall", 1)
    frontier = agent.evidence_frontier(st=state)
    assert not frontier.values.get("set:Ssmall")
    for action in (
        {"name": "Filter", "args": {"from_set": "Ssmall", "attr": "field.f0", "op": ">", "value": 120}},
        {"name": "OrderBy", "args": {"from_set": "Ssmall", "attr": "field.f0", "dir": "DESC"}},
    ):
        plan = agent.offline_grounding_plan(action, st=state)
        assert plan.ready and plan.next_action == action
        assert not plan.prerequisites


def test_aggregate_feature_values_batches_2000_ids_and_merges_exact_counts(monkeypatch):
    graph = FBGraphFuncs.__new__(FBGraphFuncs)
    queries = []

    def rows(query):
        queries.append(query)
        return [
            ("2010-01-01", "17"),
            ("2011-01-01", "26"),
            ("2012-01-01", "11"),
        ]

    graph._sparql_rows = rows
    graph._profile_emit = lambda *_args, **_kwargs: None
    monkeypatch.setenv("FB_FEATURE_VALUE_BATCH_SIZE", "64")
    source = {"op": "ids", "ids": [f"m.feature_{idx}" for idx in range(2000)]}

    result = graph.aggregate_feature_values(source, "projects.project.start_date")

    assert result["status"] == "ok"
    assert result["distinct_count"] == 3
    assert [row["value"] for row in result["values"]] == [
        "2010-01-01",
        "2011-01-01",
        "2012-01-01",
    ]
    assert [row["frequency"] for row in result["values"]] == [544, 832, 352]
    assert len(queries) == 32
    assert all("GROUP BY ?value" in query for query in queries)
    assert all("COUNT(DISTINCT ?x)" in query for query in queries)
    assert all("BIND(IF(isIRI(?raw_value)" in query for query in queries)
    assert all("REPLACE(STR(?raw_value)" in query for query in queries)
    assert all(query.count("fb:m.feature_") <= 64 for query in queries)
    assert result["debug"]["strategy"] == "chunked_complete_member_values"


def test_aggregate_feature_values_compiles_complete_backend_expression():
    graph = FBGraphFuncs.__new__(FBGraphFuncs)
    queries = []
    graph._sparql_rows = lambda query: (
        queries.append(query) or [("2011-01-01", "2")]
    )
    graph._profile_emit = lambda *_args, **_kwargs: None

    result = graph.aggregate_feature_values(
        {
            "op": "hop",
            "src_expr": {"op": "ids", "ids": ["m.1"]},
            "rel": "projects.project.start_date",
        },
        "projects.project.start_date",
    )

    assert result["status"] == "ok"
    assert result["values"] == [{"value": "2011-01-01", "frequency": 2}]
    assert result["debug"]["strategy"] == "compiled_complete_backend_expr"
    assert len(queries) == 1
    assert "fb:projects.project.start_date" in queries[0]
    assert "fb:m.1" in queries[0]


def test_canonical_name_projection_applies_public_english_language_guard():
    graph = FBGraphFuncs.__new__(FBGraphFuncs)
    queries = []
    graph._sparql_rows = lambda query: (queries.append(query) or [("Australian Open", "1")])
    graph._profile_emit = lambda *_args, **_kwargs: None

    result = graph.aggregate_feature_values({"op": "ids", "ids": ["m.05ftlg"]}, "name")

    assert result["status"] == "ok"
    assert len(queries) == 1
    assert "LANGMATCHES(LANG(?raw_value), 'en')" in queries[0]


def test_explicit_type_object_name_projection_remains_multilingual():
    graph = FBGraphFuncs.__new__(FBGraphFuncs)
    queries = []
    graph._sparql_rows = lambda query: (queries.append(query) or [("Australian Open", "1")])
    graph._profile_emit = lambda *_args, **_kwargs: None

    result = graph.aggregate_feature_values(
        {"op": "ids", "ids": ["m.05ftlg"]},
        "type.object.name",
    )

    assert result["status"] == "ok"
    assert len(queries) == 1
    assert "LANGMATCHES" not in queries[0]


def test_aggregate_feature_values_rejects_unsupported_backend_expression():
    graph = FBGraphFuncs.__new__(FBGraphFuncs)
    graph._sparql_rows = lambda _query: (_ for _ in ()).throw(
        AssertionError("unsupported expression must not execute")
    )

    result = graph.aggregate_feature_values(
        {"op": "unknown_algebra"},
        "projects.project.start_date",
    )

    assert result["status"] == "unsupported"
    assert result["reason"] == "unsupported_backend_expr_op:unknown_algebra"


def test_set_feature_evidence_authorizes_filter():
    agent = _evidence_agent(
        shown_sets={
            "S0": {
                **schema_frontier_observation(surface(
                    field="projects.project.start_date", value_types=("date",),
                )),
                "feat_values": {
                    "projects.project.start_date": ["2010-01-01", "2011-01-01"]
                },
            }
        }
    )
    state = {
        "last_set_id": "S0",
        "sets_meta": {"S0": {"backend_expr": {"op": "ids", "ids": ["m.1"]}}},
    }
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "projects.project.start_date",
            "op": ">=",
            "value": "2011",
        },
    }

    evidence = agent.get_visible_evidence(phase="action", st=state)
    assert evidence["visible_feat_keys_by_set"]["S0"] == {
        "projects.project.start_date"
    }
    assert agent.check_action_evidence(action, phase="action", st=state) == (True, "")


def test_filter_label_resolves_to_mid_only_when_pair_is_public_for_same_field():
    attr = "people.marriage.type_of_union"
    agent = _evidence_agent(
        shown_sets={
            "S2": {
                "display_id": "S2",
                "feat_keys": [attr],
                "feat_values": {attr: ["Marriage", "m.04ztj"]},
                "feat_entity_labels": {attr: {"m.04ztj": "Marriage"}},
            }
        }
    )
    agent._obs_entries[0]["visible_set_ids"] = ["S2"]
    agent._collect_visible_set_ids_for_observation = lambda _st: {"S2"}
    agent._label_reverse = defaultdict(set, {"marriage": {"m.04ztj"}})
    state = {
        "last_set_id": "S2",
        "sets_meta": {"S2": {"backend_expr": {"op": "ids", "ids": ["m.row"]}}},
    }

    resolved, display, label = agent._resolve_filter_value_for_attr(
        attr,
        "Marriage",
        from_set="S2",
        st=state,
    )

    assert resolved == "m.04ztj"
    assert display == "Marriage (m.04ztj)"
    assert label == "Marriage"


def test_filter_label_does_not_use_hidden_cached_mid():
    attr = "people.marriage.type_of_union"
    agent = _evidence_agent(
        shown_sets={
            "S2": {
                "display_id": "S2",
                "feat_keys": [attr],
                "feat_values": {attr: ["Marriage"]},
            }
        }
    )
    agent._obs_entries[0]["visible_set_ids"] = ["S2"]
    agent._collect_visible_set_ids_for_observation = lambda _st: {"S2"}
    agent._label_reverse = defaultdict(set, {"marriage": {"m.04ztj"}})
    state = {
        "last_set_id": "S2",
        "sets_meta": {"S2": {"backend_expr": {"op": "ids", "ids": ["m.row"]}}},
    }

    resolved, _display, label = agent._resolve_filter_value_for_attr(
        attr,
        "Marriage",
        from_set="S2",
        st=state,
    )

    assert resolved == "Marriage"
    assert label is None


def test_hidden_setop_probe_never_authorizes_online_actions():
    state = {
        "last_set_id": "S0",
        "sets_meta": {"S0": {"backend_expr": {"op": "ids", "ids": ["m.1"]}}},
    }
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "projects.project.start_date",
            "op": ">=",
            "value": "2011",
        },
    }

    public_agent = _evidence_agent(hidden_probe=False)
    public_agent._check_deferred_setop_probe = lambda **_kwargs: (_ for _ in ()).throw(
        AssertionError("hidden probe must not run")
    )
    assert public_agent.check_action_evidence(
        action, phase="action", st=state
    ) == (False, "setop_attr_not_visible")

    legacy_agent = _evidence_agent(hidden_probe=True)
    calls = []
    legacy_agent._check_deferred_setop_probe = lambda **kwargs: (
        calls.append(kwargs) or (True, "")
    )
    assert legacy_agent.check_action_evidence(
        action, phase="action", st=state
    ) == (False, "setop_attr_not_visible")
    assert calls == []


def test_nodefeature_from_incomplete_materialized_set_fails_closed():
    agent = runtime_agent()
    state = {
        "sets_meta": {
            "S0": {
                "members": ["Q1", "Q2"],
                "size": 3,
                "members_limited": False,
            }
        }
    }

    args = {"from_set": "S0", "attr": "attr:duration"}
    ok, reason, source = agent._validate_backend_preconditions("NodeFeature", args, state)
    assert (ok, reason) == (True, "")
    assert source["ok_ids"] == ["Q1", "Q2"]
    assert not source["member_ids_complete"]
    text = agent._execute_nodefeature_read(args, state, source)
    receipt = agent._pending_step_evidence["shown_sets"]["S0"]["feature_reads"]["attr:duration"]
    assert receipt["status"] == "incomplete" and not receipt["complete"]
    assert receipt["values"] == []
    assert receipt["error"] == "feature_read_candidates_incomplete"
    assert "100" not in text and "120" not in text


def test_nodefeature_uses_complete_backend_expr_when_members_are_limited():
    agent = runtime_agent()
    expression = {"op": "filter", "from": {"op": "class", "type": "Q10"}, "attr": "attr:duration"}
    state = {
        "sets_meta": {
            "S0": {
                "members": ["Q1"],
                "size": 2001,
                "members_limited": True,
                "backend_expr": expression,
            }
        }
    }

    args = {"from_set": "S0", "attr": "attr:duration"}
    ok, reason, source = agent._validate_backend_preconditions("NodeFeature", args, state)
    assert (ok, reason) == (True, "")
    assert source["ok_ids"] == ["Q1"] and not source["member_ids_complete"]
    assert source["source_backend_expr"] == expression
    assert source["source_backend_expr"] is not expression
    materialized, reads = [], []
    reader = agent.gfunc.read_feature_values

    def materialize(expr):
        materialized.append(copy.deepcopy(expr))
        return {"status": "ok", "complete": True, "members": ["Q2"]}

    def read(expr, attr, **kwargs):
        reads.append(copy.deepcopy(expr))
        return reader(expr, attr, **kwargs)

    agent.gfunc.materialize_bounded_candidates = materialize
    agent.gfunc.read_feature_values = read
    text = agent._execute_nodefeature_read(args, state, source)
    receipt = agent._pending_step_evidence["shown_sets"]["S0"]["feature_reads"]["attr:duration"]
    assert materialized == [expression]
    assert reads == [{"op": "ids", "ids": ["Q2"]}]
    assert receipt["complete"] and receipt["values"] == []
    assert "100" not in text and "120" not in text


def test_nodefeature_freezes_complete_materialized_ids_for_bounded_read():
    agent = runtime_agent()
    state = {
        "sets_meta": {
            "S0": {
                "members": ["Q1", "Q2"],
                "size": 2,
                "members_limited": False,
                "backend_expr": {
                    "op": "class", "type": "Q10",
                },
            }
        }
    }

    args = {"from_set": "S0", "attr": "attr:duration"}
    ok, reason, source = agent._validate_backend_preconditions("NodeFeature", args, state)
    assert (ok, reason) == (True, "")
    assert source["ok_ids"] == ["Q1", "Q2"] and source["member_ids_complete"]
    state["sets_meta"]["S0"]["members"].append("Q3")
    assert source["ok_ids"] == ["Q1", "Q2"]
    reads = []
    reader = agent.gfunc.read_feature_values

    def forbidden(*args, **kwargs):
        raise AssertionError("complete member IDs must not rematerialize the expression")

    def read(expr, attr, **kwargs):
        reads.append(copy.deepcopy(expr))
        return reader(expr, attr, **kwargs)

    agent.gfunc.materialize_bounded_candidates = forbidden
    agent.gfunc.read_feature_values = read
    agent._execute_nodefeature_read(args, state, source)
    receipt = agent._pending_step_evidence["shown_sets"]["S0"]["feature_reads"]["attr:duration"]
    assert reads == [{"op": "ids", "ids": ["Q1", "Q2"]}]
    assert receipt["complete"]
    assert receipt["values"] == [
        {"value": 100, "datatype": "quantity", "unit": "minute"},
        {"value": 120, "datatype": "quantity", "unit": "minute"},
    ]


def test_nodefeature_ids_validation_does_not_use_set_aggregation():
    aggregate_calls = []
    agent = GraphAgent.__new__(GraphAgent)
    agent.gfunc = SimpleNamespace(
        aggregate_feature_values=lambda *_args: aggregate_calls.append(True)
    )
    agent.nodefeature_full_values_enabled = True
    agent.set_id_remap = False
    agent.oracle_plan_runtime = False
    agent.kg_backend = "freebase_sparql"
    agent._last_large_set_gate = lambda _st: (None, None, None)
    state = {
        "sets_meta": {},
        "retrieved": {"m.1": object()},
        "last_features_map": {"m.1": ["name"]},
    }

    ok, reason, extra = agent._validate(
        "NodeFeature",
        {"ids": ["m.1"], "attr": "name"},
        state,
    )

    assert (ok, reason) == (True, "")
    assert extra["ok_ids"] == ["m.1"]
    assert aggregate_calls == []


def test_graph_agent_exposes_shared_offline_grounding_prerequisites():
    attr = "projects.project.start_date"
    agent = _evidence_agent(shown_sets={
        set_id: schema_frontier_observation(surface(scope_id=set_id, field=attr, value_types=("date",)))
        for set_id in ("S0", "S1")
    })
    agent.protocol_profile = profile_registry.resolve("CWQ")
    agent.question = "Which projects started after the observed cutoff?"
    state = {
        "sets_meta": {set_id: {"members": ["m.1"], "size": 1} for set_id in ("S0", "S1")},
    }
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": attr,
            "op": ">=",
            "value": "2011",
        },
    }
    original = copy.deepcopy(action)
    ordinary = agent.offline_grounding_plan(action, st=state)
    assert ordinary.status == "unresolved" and ordinary.reason == "setop_value_not_visible"
    assert not ordinary.prerequisites
    intent = FilterIntent(from_set="S0", attr=attr, op=">=", value_source=FeatureReference(from_set="S1", attr=attr))
    dynamic = agent.offline_grounding_plan(None, st=state, semantic_intent=intent)
    assert dynamic.next_action == {"name": "NodeFeature", "args": {"from_set": "S1", "attr": attr}}
    assert dynamic.transition_kind == "value_disclosure"
    assert dynamic.intended_action == {}
    assert "value" not in intent.to_dict()
    assert action == original


@pytest.mark.parametrize("dataset", ["cwq", "webqsp", "grailqa", "kqapro"])
def test_sft_next_transition_delegates_to_shared_contract_across_datasets(agent_state, dataset):
    from tests.test_sft_schema_transitions_v2 import _rollout

    agent, state = agent_state
    agent.protocol_profile = profile_registry.resolve(dataset)
    rollout = _rollout(agent, state)
    _publish_set(agent, state, "Ssmall", 3)
    agent.current_prompt()
    ordinary = {"name": "Filter", "args": {"from_set": "Ssmall", "attr": "field.f0", "op": ">", "value": 120}}
    hidden_value = copy.deepcopy(ordinary)
    hidden_value["args"]["value"] = 981273
    overlap = {"name": "Filter", "args": {"from_set": "Ssmall", "attr": "overlap", "op": "overlap",
                "value": ["field.f0", "field.f1", "2000-01-01", "2000-12-31"]}}
    for action in (ordinary, hidden_value, overlap):
        step = {"kind": "filter", "filter": copy.deepcopy(action["args"])}
        shared = agent.plan_next_transition(step, state)
        transition = rollout._next_plan_transition(step)
        assert transition == shared
        if action != hidden_value:
            assert not transition.prerequisites
            assert (transition.next_action or {}).get("name") != "NodeFeature"
    assert rollout._next_plan_transition({"kind": "filter", "filter": ordinary["args"]}).ready
    hidden = rollout._next_plan_transition({"kind": "filter", "filter": hidden_value["args"]})
    # The shared offline adapter explicitly requests a public field read.
    # The raw online action remains unauthorized until its value is disclosed.
    assert hidden.reason == "filter_value_evidence_required"
    assert not hidden.ready and hidden.next_action == {
        "name": "NodeFeature", "args": {"from_set": "Ssmall", "attr": "field.f0"}}
    assert agent.offline_grounding_plan(hidden_value).reason == "setop_value_not_visible"


def test_public_grounding_records_attribute_and_value_observation_sources():
    agent = _evidence_agent(
        shown_sets={
            "S0": {
                **schema_frontier_observation(surface(
                    field="projects.project.start_date", value_types=("date",),
                )),
                "feat_values": {"projects.project.start_date": ["2011-01-01"]},
            }
        }
    )
    agent.question = "Which project was active then?"
    state = {
        "sets_meta": {"S0": {"members": ["m.1"], "size": 1}},
        "last_set_id": "S0",
    }
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "projects.project.start_date",
            "op": ">=",
            "value": "2011",
        },
    }

    assert agent.check_action_grounding(action, phase="action", st=state) == (True, "")
    attr_source = agent._last_action_grounding["attr_source"]
    assert attr_source["kind"] == "observation"
    assert attr_source["observation_id"] == "O1"
    assert attr_source["scope"] == "entity_set:S0"
    assert attr_source["entry_id"] == "projects.project.start_date"
    assert attr_source["value_types"] == ["date"]
    assert attr_source["capability"] == "filter"
    assert agent._last_action_grounding["value_source"]["kind"] == "observation"
    assert agent._last_action_grounding["value_source"]["observation_id"] == "O1"
    assert agent._last_action_grounding["value_source"]["scope"] == "set:S0"
    assert agent._last_action_grounding["value_source"]["scope_match"] is True


def test_public_grounding_matches_freebase_timezone_date_lexical_form():
    assert grounding_atoms_match(
        "1915-06-09",
        "1915-06-09-08:00",
    )
    assert grounding_atoms_match(
        "2011-10-30",
        "2011-10-30+00:00",
    )
    assert not grounding_atoms_match(
        "2011-10-29",
        "2011-10-30-08:00",
    )


def test_public_grounding_does_not_treat_type_schema_as_visible_feature():
    agent = _evidence_agent(hidden_probe=False)
    agent.question = "Which item has the requested value?"
    agent._obs_entries[0]["shown_nodes"] = {
        "m.1": {"feat_keys": ["node_type"], "feat_values": {}}
    }
    agent._visible_relation_surface_for_node = lambda *_args, **_kwargs: {
        "visible_rels": []
    }
    agent._visible_member_type_supports_attr = lambda *_args, **_kwargs: True
    state = {
        "sets_meta": {"S0": {"members": ["m.1"], "size": 1}},
        "last_set_id": "S0",
    }
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "government.government_position_held.to",
            "op": ">=",
            "value": "1915-06-09",
        },
    }

    assert agent.check_action_grounding(action, phase="action", st=state) == (
        False,
        "setop_attr_not_visible",
    )


def test_authorization_applies_public_grounding_to_setops():
    agent = _evidence_agent(hidden_probe=False)
    agent.question = "Which item qualifies?"
    agent._validate = lambda _name, _args, _state: (True, "", {})
    state = {
        "sets_meta": {"S0": {"members": ["m.1"], "size": 1}},
        "last_set_id": "S0",
    }
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "government.government_position_held.to",
            "op": ">=",
            "value": "1915-06-09",
        },
    }

    assert agent.authorize_action(action, runtime_state=state) == (
        False,
        "setop_attr_not_visible",
    )
    assert agent.check_action_grounding(action, phase="action", st=state) == (
        False,
        "setop_attr_not_visible",
    )


def test_public_grounding_never_calls_backend_or_plan_helpers():
    class BackendBomb:
        def __getattr__(self, name):
            raise AssertionError(f"public grounding touched backend: {name}")

    agent = _evidence_agent(
        hidden_probe=False,
        shown_sets={
            "S0": {
                **schema_frontier_observation(surface(
                    field="project.start_date", value_types=("date",),
                )),
                "feat_values": {"project.start_date": ["2012"]},
            }
        },
    )
    agent.question = "Which project started after 2012?"
    agent.gfunc = BackendBomb()
    agent.plan_linear = [
        {
            "kind": "filter",
            "filter": {"resolved_value": "gold-only-value"},
        }
    ]
    state = {
        "sets_meta": {"S0": {"members": ["m.1"], "size": 1}},
        "last_set_id": "S0",
    }
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "project.start_date",
            "op": ">=",
            "value": "2012",
        },
    }

    assert agent.check_action_grounding(action, phase="action", st=state) == (
        True,
        "",
    )
    assert agent._last_action_grounding["uses_backend_probe"] is False
    assert agent._last_action_grounding["uses_gold_plan"] is False
    hidden_gold = copy.deepcopy(action)
    hidden_gold["args"]["value"] = "gold-only-value"
    assert agent.check_action_grounding(hidden_gold, phase="action", st=state) == (
        False, "setop_value_not_visible",
    )
    assert agent._last_action_grounding["uses_backend_probe"] is False
    assert agent._last_action_grounding["uses_gold_plan"] is False


def test_expandseq_checks_do_not_consume_live_relation_frontier(agent_state):
    from tot.agent.search_node import SearchNode

    agent, live_state = agent_state
    _publish_set(agent, live_state, "S0", 1)
    agent._current = SearchNode(live_state, "Observation: " + agent._obs_entries[-1]["text"], 1, step_no=1)
    original_state = copy.deepcopy(live_state)
    original_runtime = agent._snapshot_expand_runtime_state()
    original_observations = copy.deepcopy(agent._obs_entries)
    action = {
        "name": "ExpandSeq",
        "args": {
            "steps": [
                {
                    "from_set": "S0",
                    "category_ids": ["relation.places"],
                }
            ]
        },
    }

    assert agent.authorize_action(action, runtime_state=live_state) == (True, "")
    assert live_state["sets_meta"] == original_state["sets_meta"]
    assert live_state["schema_navigation"] == original_state["schema_navigation"]
    assert agent._snapshot_expand_runtime_state() == original_runtime
    assert agent._obs_entries == original_observations
    assert agent.check_action_grounding(action, phase="action", st=live_state) == (
        True,
        "",
    )
    assert live_state["sets_meta"] == original_state["sets_meta"]
    assert live_state["schema_navigation"] == original_state["schema_navigation"]
    assert agent._snapshot_expand_runtime_state() == original_runtime
    assert agent._obs_entries == original_observations


def test_node_feature_from_set_alignment_does_not_require_materialized_ids():
    step = {
        "uid": "nf-1",
        "kind": "node_feature_scan",
        "requires": ["S0"],
        "produces": "Ans",
        "node_feature_scan": {"from_set": "S0", "attr": "name"},
    }
    sets_meta = {
        "S0": {
            "backend_expr": {"op": "ids", "ids": ["m.1", "m.2"]},
            "members": ["m.1", "m.2"],
        }
    }
    meta = {
        "op": "node_feature_scan",
        "from_set": "S0",
        "attr": "name",
        "actual": {
            "kind": "node_feature_scan",
            "from_set": "S0",
            "attr": "name",
            "value": ["One", "Two"],
        },
    }

    ok, reason, _alignment_set, kind = _evaluate_meta(
        step, meta, sets_meta, agent=None
    )

    assert (ok, reason, kind) == (True, "", "node_feature_scan")


def test_sft_replay_discloses_explicit_reference_then_rechecks_filter(agent_state):
    agent, state = agent_state
    rollout = _rollout(agent, state, values=(125,))
    step = _dynamic_step()
    first_transition = agent.plan_next_transition(step, state)
    rollout.run([step])

    assert rollout.env.actions[0] == first_transition.next_action
    assert [action["name"] for action in rollout.env.actions] == ["Expand", "Expand", "NodeFeature", "Filter"]
    assert rollout.env.actions[2]["args"] == {"from_set": "S1", "attr": "field.f0"}
    assert rollout.env.actions[-1]["args"] == {
        "from_set": "S0", "attr": "field.f0", "op": ">", "value": 125, "value_type": "type.int",
    }
    action_records = [record for record in rollout.records if record["phase"] == "action"]
    assert [record["action_json"]["name"] for record in action_records] == [
        "Expand", "Expand", "NodeFeature", "Filter",
    ]
    assert [record["meta"]["transition_kind"] for record in action_records] == [
        "schema_disclosure", "schema_disclosure", "value_disclosure", "semantic_action",
    ]
    assert all(record["meta"]["grounding_provenance"]["allowed"] for record in action_records)
    assert "125" not in action_records[2]["state"]
    assert "125" in action_records[3]["state"]
    assert rollout.warning_events == []
