import copy
import json
from types import SimpleNamespace

import pytest

import tot.sft.generate_freebase_plan_sft as generate_sft
from tot.agent.GraphAgent import GraphAgent
from tot.protocol.evidence import EvidenceFrontier, EvidenceFrontierBuilder, schema_frontier_observation
from tot.protocol.authorization import authorize, AuthorizationResult
from tot.protocol.catalog import SchemaBinding, SchemaCategory, SchemaEntry, SchemaNavigationPolicy, SchemaNavigator, SchemaTaxonomy, SchemaView
from tot.protocol.grounding import grounding_planner, GroundingPlan
from tot.planner.plan_actions import PlanExecutionView, plan_action_adapter
from tot.sft.generate_freebase_plan_sft import PlanRollout, _build_llm_from_args


class _FakeAgent:
    def __init__(self, surfaces):
        self._surfaces = surfaces
        self.gfunc = object()

    def _visible_relation_surface_for_node(
        self,
        node_id,
        *,
        phase="action",
        st=None,
    ):
        return self._surfaces.get(str(node_id), {})

    @staticmethod
    def _canonical_rel_for_visibility(value):
        return str(value or "")

    @staticmethod
    def _visible_exact_set_for_nodes(_st, _node_ids, *, phase=None):
        return None

    def _runtime_category_path_for_rel(self, grouped, rel_gt, visible_category_ids):
        return GraphAgent._runtime_category_path_for_rel(
            self,
            grouped,
            rel_gt,
            visible_category_ids,
        )

    def _relation_groups_for_key(self, key):
        for surface in self._surfaces.values():
            if surface.get("group_key") == key:
                return surface.get("grouped")
        return None

    def _catalog_navigation_for_hop(self, action_gt, *, phase=None, st=None):
        return GraphAgent._catalog_navigation_for_hop(
            self,
            action_gt,
            phase=phase,
            st=st,
        )

    def build_catalog_navigation_probe(self, action_gt, *, phase=None, st=None):
        return GraphAgent.build_catalog_navigation_probe(
            self,
            action_gt,
            phase=phase,
            st=st,
        )

    def _legacy_catalog_probe_view(self, action, probe):
        return GraphAgent._legacy_catalog_probe_view(self, action, probe)

    def evaluate_hop_visibility(self, action_gt, *, phase="action", st=None):
        return GraphAgent.evaluate_hop_visibility(
            self,
            action_gt,
            phase=phase,
            st=st or {"sets_meta": {}},
        )

    def offline_grounding_probe(self, action_gt, *, phase="action"):
        # Generator tests keep exercising the real catalog navigator. Shared
        # GroundingPlanner authorization itself is covered in protocol tests.
        result = self.evaluate_hop_visibility(
            action_gt,
            phase=phase,
            st={"sets_meta": {}},
        )
        result["checked"] = True
        return result


class _SchemaAgent(_FakeAgent):
    """Explicit v2 inventories using the real navigator and authorization."""

    def __init__(self, node_ids, reachable=None):
        super().__init__({})
        entry_ids = ("rel.visible", "rel.second", "rel.other1", "rel.other2", "rel.target")
        entries = tuple(SchemaEntry(key, ("hop",), label=key, scope_kinds=("entity",),
                                    directions=("forward",)) for key in entry_ids)
        self.taxonomy = SchemaTaxonomy(
            provider_id="sft-explicit-schema-fixture", entries=entries, root_ids=("relation",),
            categories=(
                SchemaCategory("relation", ("hop",), "Relations", child_ids=("relation.people", "relation.metrics")),
                SchemaCategory("relation.people", ("hop",), "People", parent_id="relation", child_ids=("relation.people.roles",)),
                SchemaCategory("relation.people.roles", ("hop",), "Roles", parent_id="relation.people", entry_ids=entry_ids[:2]),
                SchemaCategory("relation.metrics", ("hop",), "Measurements", parent_id="relation",
                               page_ids=("relation.metrics.p01", "relation.metrics.p02", "relation.metrics.p03")),
                *(SchemaCategory(f"relation.metrics.p0{index + 1}", ("hop",), f"Measurement page {index + 1}",
                                 parent_id="relation.metrics", entry_ids=(key,), is_page=True, page_index=index + 1)
                  for index, key in enumerate(entry_ids[2:])),
            ),
            policy=SchemaNavigationPolicy(direct_display_threshold=1, leaf_entry_budget=2, page_size=1),
        )
        self.navigator = SchemaNavigator(self.taxonomy)
        keys = entry_ids if reachable is None else tuple(reachable)
        self.views = {node_id: SchemaView(node_id, self.taxonomy.digest, keys, scope_kind="entity",
                                         bindings=tuple(SchemaBinding(key, ("hop",), "forward") for key in keys))
                      for node_id in node_ids}
        self.nav_states = {node_id: self.navigator.initial_state(view) for node_id, view in self.views.items()}

    def _schema_context(self, _state, scope):
        view, state = self.views[scope.id], self.nav_states[scope.id]
        return self.navigator, view, state, {}, self.navigator.frontier(view, state)

    def frontier(self):
        shown = {node_id: schema_frontier_observation(self.navigator.frontier(view, self.nav_states[node_id]))
                 for node_id, view in self.views.items()}
        return EvidenceFrontierBuilder.from_observation_records(entries=[{"shown_nodes": shown}])

    def evidence_frontier(self, *, phase="action", st=None):
        return self.frontier()

    def expand(self, action):
        assert action["name"] == "Expand"
        assert authorize(action, self.frontier()).allowed
        for node_id in action["args"]["node_ids"]:
            for category in action["args"]["category_ids"]:
                transition = self.navigator.apply_expand(self.views[node_id], self.nav_states[node_id], category)
                assert transition.ok
                self.nav_states[node_id] = transition.state

    def _plan_action_execution_view(self, state):
        return PlanExecutionView(members=lambda _ref: tuple(self.views))

    def offline_grounding_plan(self, action, *, st=None, semantic_intent=None):
        return grounding_planner.plan(action, self.frontier(), semantic_intent=semantic_intent,
                                      catalog_navigator=lambda action: self.build_catalog_navigation_probe(action, st=st or {}))

    plan_next_transition = GraphAgent.plan_next_transition


def _make_schema_rollout(node_ids=("m.1",), *, reachable=None):
    rollout = _make_rollout(strict_expand_parity=True, surfaces={})
    rollout.agent = _SchemaAgent(node_ids, reachable)
    return rollout


def _hop_step(action):
    args = action["args"]
    return {"kind": "hop", "hop": {"src": list(args["src"]), "rel": args["rel"],
                                     "k": args.get("k", 1), "reverse": action["name"] == "ReverseHop"}}


class _BuildAgentProbe:
    def __init__(self, llm, args, prompt):
        self.llm = llm
        self.args = args
        self.prompt = prompt
        self.gfunc = SimpleNamespace(enable_filter_icontains_fallback=True)


class _BackendMaterializer:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def materialize_backend_expr(self, expr, *, sample_limit):
        self.calls.append((copy.deepcopy(expr), sample_limit))
        return copy.deepcopy(self.result)


def _make_rollout(*, strict_expand_parity, surfaces):
    rollout = PlanRollout.__new__(PlanRollout)
    rollout.agent = _FakeAgent(surfaces)
    rollout.strict_expand_parity = bool(strict_expand_parity)
    rollout.expand_inject_max_retry = 1
    rollout.uid_to_set = {}
    rollout.sets = {}
    rollout.member_level_set_remap = {}
    return rollout


def test_declared_set_handle_wins_over_colliding_step_uid_alias():
    rollout = _make_rollout(strict_expand_parity=True, surfaces={})
    rollout.uid_to_set = {
        "s2": "S10",
        "S2": "S10",
        "s10": "S9",
        "S10": "S9",
    }

    assert rollout._resolve_ref("S10") == "S10"
    assert rollout._resolve_ref("s10") == "S9"


def test_typed_plan_set_usage_uses_canonical_action_registry_name():
    rollout = _make_rollout(strict_expand_parity=True, surfaces={})
    rollout._resolve_ref = lambda value: value

    kind, refs = rollout._step_direct_set_usage(
        {
            "kind": "matchfact",
            "matchfact": {
                "head_set": "S2",
                "tail_set": "S3",
                "key": "rel:spouse",
            },
        }
    )

    assert kind == "matchfact"
    assert refs == ["S2", "S3"]


def test_members_for_ref_materializes_complete_backend_backed_set(monkeypatch):
    rollout = _make_rollout(strict_expand_parity=True, surfaces={})
    materializer = _BackendMaterializer(
        {
            "status": "ok",
            "members": ["m.answer1", "m.answer2"],
            "members_limited": False,
        }
    )
    rollout.agent.gfunc = materializer
    rollout.backend_exprs = {"S8": {"op": "ids", "ids": ["m.answer1", "m.answer2"]}}
    rollout.sets = {"S8": []}
    rollout.plan_set_to_runtime = {}
    rollout.declared_plan_sets = {"S8"}
    monkeypatch.setenv("TOT_SFT_FINAL_MATERIALIZE_LIMIT", "10")

    assert rollout._members_for_ref("S8") == ["m.answer1", "m.answer2"]
    assert materializer.calls == [
        ({"op": "ids", "ids": ["m.answer1", "m.answer2"]}, 11)
    ]


def test_members_for_ref_rejects_truncated_backend_materialization(monkeypatch):
    rollout = _make_rollout(strict_expand_parity=True, surfaces={})
    rollout.agent.gfunc = _BackendMaterializer(
        {
            "status": "ok",
            "members": ["m.partial"],
            "members_limited": True,
        }
    )
    rollout.backend_exprs = {"S8": {"op": "ids", "ids": ["m.partial"]}}
    rollout.sets = {"S8": []}
    rollout.plan_set_to_runtime = {}
    rollout.declared_plan_sets = {"S8"}
    monkeypatch.setenv("TOT_SFT_FINAL_MATERIALIZE_LIMIT", "10")

    assert rollout._members_for_ref("S8") == []


def test_unmaterialized_declared_set_is_preserved_in_set_operation():
    rollout = _make_rollout(strict_expand_parity=True, surfaces={})
    rollout.uid_to_set = {
        "s0": "S0",
        "S0": "S0",
        "s2": "S10",
        "S2": "S10",
        "s10": "S9",
        "S10": "S9",
    }
    rollout.sets = {"S0": ["m.anchor"]}
    rollout.backend_exprs = {"S0": {"op": "ids", "ids": ["m.anchor"]}}

    materialized = plan_action_adapter.materialize(
        {
            "uid": "s3",
            "kind": "diff",
            "requires": ["S10", "S0"],
            "diff": {"sets": ["S10", "S0"]},
            "produces": "S2",
        }, PlanExecutionView(resolve_ref=rollout._public_ref),
    )

    assert materialized.wire_action == {"name": "Diff", "args": {"sets": ["S10", "S0"]}}


def test_filter_action_exposes_dynamic_bounds_instead_of_hidden_plan_completion():
    rollout = _make_rollout(strict_expand_parity=True, surfaces={})
    rollout.backend_exprs = {"S1": {"op": "ids", "ids": ["m.row"]}}
    rollout.plan_set_to_runtime = {}
    rollout.declared_plan_sets = {"S1", "S2"}

    materialized = plan_action_adapter.materialize(
        {
            "uid": "s2",
            "kind": "filter",
            "requires": ["S1"],
            "produces": "S2",
            "filter": {
                "from_set": "S1",
                "attr": "overlap",
                "op": "",
                "value": (
                    "government.government_position_held.from",
                    "government.government_position_held.to",
                    "reference_interval",
                    "reference_interval",
                ),
                "dynamic_bounds": {
                    "anchor_id": "m.081pw",
                    "start_attr": "time.event.start_date",
                    "end_attr": "time.event.end_date",
                },
                "overlap_ops": ("<", ">"),
                "temporal_value_source": "reference_entity",
            },
        }, PlanExecutionView(has_backend_expr=lambda _ref: True),
    )

    action = materialized.wire_action
    assert action["args"]["dynamic_bounds"]["anchor_id"] == "m.081pw"
    assert action["args"]["overlap_ops"] == ["<", ">"]
    assert "temporal_value_source" not in action["args"]


def test_plan_output_binds_to_actual_public_runtime_set():
    rollout = _make_rollout(strict_expand_parity=True, surfaces={})
    state = {
        "set_internal_to_display": {"__auto_set_2": "S2"},
        "set_display_to_internal": {"S2": "__auto_set_2"},
    }
    rollout.agent = SimpleNamespace(
        set_id_remap=True,
        _current=SimpleNamespace(state=state),
        _to_display_set_id=lambda _state, ref: _state["set_internal_to_display"].get(ref),
    )
    rollout.sets = {
        "__auto_set_2": ["m.result"],
        "S2": ["m.result"],
    }
    rollout.plan_set_to_runtime = {}
    rollout.declared_plan_sets = {"S10"}

    rollout._bind_plan_output_to_runtime("S10", {"set": "__auto_set_2"})

    assert rollout.plan_set_to_runtime == {"S10": "S2"}
    assert rollout._resolve_ref("S10") == "S2"


@pytest.mark.parametrize("value,expected", [(0, ["0"]), (2, ["2"]), (False, ["no"])])
def test_typed_finish_reads_the_bound_runtime_handle_after_plan_rewrite(value, expected):
    rollout = _make_rollout(strict_expand_parity=True, surfaces={})
    state = {"sets_meta": {"__auto_set_6": {"value": value}},
             "set_internal_to_display": {"__auto_set_6": "S6"},
             "set_display_to_internal": {"S6": "__auto_set_6"}}
    rollout.plan_set_to_runtime = {"S7": "S6"}
    rollout.declared_plan_sets = {"S7"}
    rollout.agent = SimpleNamespace(
        set_id_remap=True, kg_backend="kqapro", _current=SimpleNamespace(state=state),
        _resolve_set_ref_internal=lambda state, ref: state["set_display_to_internal"].get(ref),
        _to_display_set_id=lambda state, ref: state["set_internal_to_display"].get(ref, ref),
    )
    assert rollout._typed_final_values("S7") == expected


def test_build_agent_online_contract_and_filter_off_are_explicit(monkeypatch, tmp_path):
    monkeypatch.setattr(generate_sft, "GraphAgent", _BuildAgentProbe)

    agent = generate_sft.build_agent(
        "CWQ",
        tmp_path,
        object(),
        execution_contract="online",
        relation_filter_mode="off",
        stage_budget=50,
    )

    assert agent.args.oracle_plan_runtime is False
    assert agent.args.disable_relation_filter is True
    assert agent.args.stage_budget == 50
    assert not hasattr(agent.args, "enable_relation_filter")


def test_build_agent_defaults_to_public_online_contract_and_disables_filter(monkeypatch, tmp_path):
    monkeypatch.setattr(generate_sft, "GraphAgent", _BuildAgentProbe)

    agent = generate_sft.build_agent("CWQ", tmp_path, object())

    assert agent.args.oracle_plan_runtime is False
    assert agent.args.relation_filter_mode == "off"
    assert agent.args.disable_relation_filter is True
    assert not hasattr(agent.args, "enable_relation_filter")


def test_next_transition_resolves_public_namespace_before_single_agent_owner():
    calls = []
    state = {"set_internal_to_display": {"__auto_set_0": "S0", "__auto_set_1": "S1"}}
    class Agent:
        set_id_remap = True
        _current = SimpleNamespace(state=state)

        def plan_next_transition(self, step, state_arg):
            calls.append((copy.deepcopy(step), state_arg))
            materialized = plan_action_adapter.materialize(step, PlanExecutionView())
            return grounding_planner.plan(materialized.wire_action, EvidenceFrontier(sets={"S0": {}, "S1": {}}))

    rollout = _make_rollout(strict_expand_parity=True, surfaces={})
    rollout.agent = Agent()
    step = {"kind": "diff", "diff": {"sets": ["__auto_set_0", "__auto_set_1"]}}
    result = rollout._next_plan_transition(step)
    assert result.ready and result.next_action == {"name": "Diff", "args": {"sets": ["S0", "S1"]}}
    assert calls == [({"kind": "diff", "diff": {"sets": ["S0", "S1"]}, "requires": []}, state)]
    assert step["diff"]["sets"] == ["__auto_set_0", "__auto_set_1"]


def test_sft_next_transition_calls_real_agent_owner_once():
    class Agent(_SchemaAgent):
        def __init__(self):
            super().__init__(("m.1",))
            self.calls = []

        def plan_next_transition(self, step, state=None):
            self.calls.append(copy.deepcopy(step))
            return super().plan_next_transition(step, state)

    rollout = _make_schema_rollout()
    rollout.agent = Agent()
    step = _hop_step({"name": "ForwardHop", "args": {"src": ["m.1"], "rel": "rel.visible"}})
    result = rollout._next_plan_transition(step)
    assert rollout.agent.calls == [{**step, "requires": []}]
    assert result.transition_kind == "schema_disclosure"
    assert result.next_action["args"]["category_ids"] == ["relation.people"]


def _public_relation_frontier(entries):
    taxonomy = SchemaTaxonomy(
        provider_id="declared-alias-test", entries=tuple(entries), root_ids=("relations",),
        categories=(SchemaCategory("relations", ("hop",), "Relations", entry_ids=tuple(entry.public_id for entry in entries)),),
    )
    navigator = SchemaNavigator(taxonomy)
    view = SchemaView("m.source", taxonomy.digest, tuple(entry.public_id for entry in entries), scope_kind="entity",
                      bindings=tuple(SchemaBinding(entry.public_id, ("hop",), direction)
                                     for entry in entries for direction in entry.directions))
    public = schema_frontier_observation(navigator.frontier(view, navigator.initial_state(view)))
    return EvidenceFrontierBuilder.from_observation_records(entries=[{"shown_nodes": {"m.source": public}}])


def _runtime_hop_materialization(relation, *, reverse=False):
    def forbidden(*args, **kwargs):
        raise AssertionError("Planning must not try backend relations to manufacture equivalence")
    agent = GraphAgent.__new__(GraphAgent)
    agent.gfunc = SimpleNamespace(hop_k=forbidden, hop_k_strict=forbidden, execute_sparql=forbidden)
    agent.set_id_remap = False
    state = {"sets_meta": {"S0": {"members": ["m.source"], "size": 1}}}
    return plan_action_adapter.materialize(
        {"kind": "hop", "hop": {"src": ["m.source"], "rel": relation, "reverse": reverse}},
        agent._plan_action_execution_view(state),
    )


@pytest.mark.parametrize(("planned", "visible"), [
    ("location.country.official_language", "language.human_language.countries_spoken_in"),
    ("location.statistical_region.places_imported_from", "location.statistical_region.places_exported_to"),
    ("location.location.contains", "travel.travel_destination.tourist_attractions"),
])
def test_hidden_relation_is_not_rewritten_from_equal_backend_results(planned, visible):
    materialized = _runtime_hop_materialization(planned)
    assert materialized.wire_action["args"]["rel"] == planned
    frontier = _public_relation_frontier([SchemaEntry(visible, ("hop",), scope_kinds=("entity",), directions=("forward",))])
    result = grounding_planner.plan(materialized.wire_action, frontier)
    assert not result.ready and result.next_action is None
    assert not result.authorization.allowed


def test_public_ontology_alias_is_authorized_without_changing_direction():
    materialized = _runtime_hop_materialization("parent", reverse=True)
    frontier = _public_relation_frontier([SchemaEntry("rel.parent", ("hop",), aliases=("parent",),
                                                     scope_kinds=("entity",), directions=("forward", "reverse"))])
    result = grounding_planner.plan(materialized.wire_action, frontier)
    assert result.ready
    assert result.authorization.canonical_action == {"name": "Hop", "args": {"src": ["m.source"], "rel": "rel.parent", "k": 1, "reverse": True}}
    assert materialized.wire_action["args"]["rel"] == "parent"


def test_ambiguous_public_alias_is_rejected_without_backend_tiebreak():
    frontier = _public_relation_frontier([SchemaEntry(key, ("hop",), aliases=("partner",),
                                                     scope_kinds=("entity",), directions=("forward",))
                                          for key in ("rel.trade", "rel.spouse")])
    materialized = _runtime_hop_materialization("partner")
    result = grounding_planner.plan(materialized.wire_action, frontier)
    assert not result.ready and result.next_action is None
    assert not result.authorization.allowed




def test_next_transition_uses_only_visible_categories():
    rollout = _make_schema_rollout()
    action = {"name": "ForwardHop", "args": {"src": ["m.1"], "rel": "rel.visible", "k": 1}}
    first = rollout._next_plan_transition(_hop_step(action))
    assert first.transition_kind == "schema_disclosure"
    assert first.next_action == {"name": "Expand", "args": {"node_ids": ["m.1"], "category_ids": ["relation.people"]}}
    assert "relation.people.roles" not in rollout.agent.frontier().schema_frontiers["entity:m.1"]["visible_category_ids"]
    rollout.agent.expand(first.next_action)
    second = rollout._next_plan_transition(_hop_step(action))
    assert second.ready and second.next_action == action


def test_next_transition_discloses_each_source_scope_sequentially():
    rollout = _make_schema_rollout(("m.1", "m.2"))
    action = {"name": "ForwardHop", "args": {"src": ["m.1", "m.2"], "rel": "rel.visible", "k": 1}}
    steps = []
    for _ in range(2):
        result = rollout._next_plan_transition(_hop_step(action))
        assert result.transition_kind == "schema_disclosure" and len(result.prerequisites) == 1
        next_action = result.next_action
        steps.append(next_action["args"])
        rollout.agent.expand(next_action)
    assert steps == [
        {"node_ids": ["m.1"], "category_ids": ["relation.people"]},
        {"node_ids": ["m.2"], "category_ids": ["relation.people"]},
    ]
    assert rollout._next_plan_transition(_hop_step(action)).ready


def test_next_transition_uses_source_order_not_category_buckets():
    rollout = _make_schema_rollout(("m.1", "m.2", "m.3"))
    rollout.agent.expand({"name": "Expand", "args": {"node_ids": ["m.1"], "category_ids": ["relation.people"]}})
    action = {"name": "ForwardHop", "args": {"src": ["m.1", "m.2", "m.3"], "rel": "rel.visible", "k": 1}}
    first = rollout._next_plan_transition(_hop_step(action))
    assert first.next_action == {"name": "Expand", "args": {"node_ids": ["m.2"], "category_ids": ["relation.people"]}}
    rollout.agent.expand(first.next_action)
    second = rollout._next_plan_transition(_hop_step(action))
    assert second.next_action == {"name": "Expand", "args": {"node_ids": ["m.3"], "category_ids": ["relation.people"]}}
    assert rollout.agent.taxonomy.digest == rollout.agent.views["m.1"].taxonomy_digest == rollout.agent.views["m.2"].taxonomy_digest




@pytest.mark.parametrize("action", [
    {"name": "Intersect", "args": {"sets": ["S1", "S3"]}},
    {"name": "Filter", "args": {"from_set": "S1", "attr": "height", "op": "==", "value": "2"}},
])
def test_set_view_uses_shared_runtime_gate_not_a_future_gold_plan(action):
    from tot.protocol.grounding import GroundingPlanner
    from tests.test_schema_evidence_v2 import evidence, surface

    frontier = evidence(surface(scope_id="S1"), surface(scope_id="S3"))
    transition = GroundingPlanner().plan(action, frontier, runtime_control={
        "state": "pending_decision", "set": "S1", "source_available": True,
    })
    assert transition.next_action == {"name": "SetView", "args": {"set": "S1", "mode": "compress"}}
    assert transition.source == "runtime_control"
    assert not hasattr(PlanRollout, "_gt_set_view_mode")


def test_next_transition_schedules_visible_page_frontier_not_parent():
    rollout = _make_schema_rollout()
    rollout.agent.expand({"name": "Expand", "args": {"node_ids": ["m.1"], "category_ids": ["relation.metrics"]}})
    action = {"name": "ForwardHop", "args": {"src": ["m.1"], "rel": "rel.target", "k": 1}}
    first = rollout._next_plan_transition(_hop_step(action))
    assert first.next_action == {"name": "Expand", "args": {"node_ids": ["m.1"], "category_ids": ["relation.metrics.p02"]}}
    hidden = {"name": "Expand", "args": {"node_ids": ["m.1"], "category_ids": ["relation.metrics.p03"]}}
    assert not authorize(hidden, rollout.agent.frontier()).allowed
    rollout.agent.expand(first.next_action)
    second = rollout._next_plan_transition(_hop_step(action))
    assert second.next_action == hidden
    rollout.agent.expand(hidden)
    assert rollout._next_plan_transition(_hop_step(action)).ready


def test_next_transition_does_not_force_grouping_on_plain_relations():
    rollout = _make_schema_rollout(reachable=("rel.visible",))
    action = {"name": "ForwardHop", "args": {"src": ["m.1"], "rel": "rel.visible", "k": 1}}
    plan = rollout._next_plan_transition(_hop_step(action))
    assert plan.ready and not plan.prerequisites
    assert plan.next_action == action
    public = rollout.agent.frontier().schema_frontiers["entity:m.1"]
    assert [entry["public_id"] for entry in public["entries"]] == ["rel.visible"]
    assert public["visible_category_ids"] == []


def test_next_transition_skips_expand_when_rel_already_visible_in_mixed_surface():
    rollout = _make_schema_rollout()
    rollout.agent.expand({"name": "Expand", "args": {"node_ids": ["m.1"], "category_ids": ["relation.people"]}})
    action = {"name": "ForwardHop", "args": {"src": ["m.1"], "rel": "rel.visible", "k": 1}}
    plan = rollout._next_plan_transition(_hop_step(action))
    assert plan.ready and not plan.prerequisites and plan.next_action == action
    public = rollout.agent.frontier().schema_frontiers["entity:m.1"]
    assert "relation.metrics" in public["visible_category_ids"]
    assert "rel.visible" in public["visible_entry_ids"]




def test_catalog_owner_resolves_group_key_from_group_ref():
    assert GraphAgent._group_key_from_ref(
        {"step_idx": 7, "node_id": "m.1"}
    ) == (7, "m.1")


@pytest.mark.parametrize("legacy_grouping_backend", ["rules", "llm"])
def test_constant_thought_backend_does_not_select_schema_protocol(monkeypatch, legacy_grouping_backend):
    monkeypatch.setenv("TOT_REL_GROUPING_BACKEND", legacy_grouping_backend)
    args = SimpleNamespace(
        llm_backend="constant",
        constant_thought="Thought: Following planner instructions.",
    )
    llm = _build_llm_from_args(args)
    assert llm.invoke("prompt") == "Thought: Following planner instructions."


def test_materialise_retrieve_does_not_precommit_set():
    class _GFunc:
        def get_feature(self, node_id, key):
            if key == "name":
                return "Node One"
            return None

    class _Agent:
        def __init__(self):
            self.gfunc = _GFunc()

    rollout = PlanRollout.__new__(PlanRollout)
    rollout.agent = _Agent()
    rollout._retrieve_use_mid = True
    rollout.sets = {"S_prev": ["m.prev"]}

    materialized = plan_action_adapter.materialize(
        {"uid": "s0", "kind": "retrieve", "produces": "S0", "retrieve": {"anchor_id": "m.1"}},
        PlanExecutionView(label_for=lambda node: rollout.agent.gfunc.get_feature(node, "name")),
    )

    action = materialized.planner_action
    assert action["name"] == "RetrieveNode"
    assert action["args"] == {"keyword": "m.1"}
    assert action["_display_keyword"] == "Node One"
    assert rollout.sets == {"S_prev": ["m.prev"]}

    rollout.qid = "q1"
    rollout.question = "Who is Node One?"
    rollout._plan_step_total = 1
    rollout.alias_view = None
    rollout.records = []
    rollout.warning_events = []
    rollout._append_sft_record(
        step_index=0,
        phase="action",
        state="prompt",
        action_text='{"name":"RetrieveNode","args":{"keyword":"Node One"}}',
        action_json=action,
    )

    record = rollout.records[0]
    expected = {"name": "RetrieveNode", "args": {"keyword": "m.1"}}
    assert record["action_json"] == expected
    assert json.loads(record["action"]) == expected

    class _AliasView:
        mode = "relation_alias"

        @staticmethod
        def text_to_alias(text):
            return text

        @staticmethod
        def action_to_alias(action_json):
            assert "_display_keyword" not in action_json
            return action_json

    rollout.alias_view = _AliasView()
    rollout.alias_mode = rollout.alias_view.mode
    rollout.records = []
    rollout._append_sft_record(
        step_index=0,
        phase="action",
        state="prompt",
        action_text='{"name":"RetrieveNode","args":{"keyword":"Node One"}}',
        action_json=action,
    )
    assert rollout.records[0]["action_json"] == expected
    assert json.loads(rollout.records[0]["action"]) == expected




def test_materialise_hop_preserves_proved_complete_singleton_set_handle():
    class _Agent(_FakeAgent):
        def get_visible_evidence(self, *, phase="action"):
            return {"visible_mids": {"m.monarch"}}

    rollout = _make_rollout(strict_expand_parity=True, surfaces={})
    rollout.agent = _Agent({})
    rollout.sets = {"S6": ["m.monarch"]}
    rollout.backend_exprs = {}

    materialized = plan_action_adapter.materialize(
        {
            "uid": "s9",
            "kind": "hop",
            "produces": "S7",
            "requires": ["S6"],
            "hop": {
                "bind_from": "S6",
                "rel": "royalty.monarch.kingdom",
                "reverse": False,
                "k": 1,
            },
        }, PlanExecutionView(has_complete_set=lambda ref: ref in rollout.sets),
    )

    assert materialized.wire_action == {
        "name": "ForwardHop",
        "args": {
            "from_set": "S6",
            "rel": "royalty.monarch.kingdom",
            "k": 1,
        },
    }








class _SchemaRuntimeAgentFixture:
    gfunc = SimpleNamespace()

    def _schema_navigator(self):
        return SchemaNavigator(SchemaTaxonomy("test", (), (), ()))

    def schema_scope_taxonomies(self):
        return {}


def test_run_does_not_commit_phantom_set_after_action_err_code():
    class _Env:
        def __init__(self):
            self.obs = "Question: test"
            self.info = {"phase": "action"}
            self.done = False
            self.action_calls = 0

        def step(self, action_obj):
            self.action_calls += 1
            return (
                "Observation: error",
                0.0,
                False,
                {
                    "err_code": "repeated_retrieve",
                    "last_action_json": '{"name":"RetrieveNode","args":{"keyword":"m.1"}}',
                    "last_observation": "Observation: error",
                    "meta": {},
                },
            )

    class _Agent(_SchemaRuntimeAgentFixture):
        _collapsed_expand_steps = set()

        def current_prompt(self):
            return "Question: test"

        def check_action_evidence(self, action, phase="action"):
            return True, ""

        def evidence_frontier(self, *, phase="action", st=None):
            return EvidenceFrontier(question="test question")

    rollout = PlanRollout.__new__(PlanRollout)
    rollout.agent = _Agent()
    rollout.env = _Env()
    rollout.qid = "q.test"
    rollout.question = "test question"
    rollout.records = []
    rollout.warning_events = []
    rollout.expand_diag_events = []
    rollout.uid_to_set = {}
    rollout.plan_goals = {}
    rollout.sets = {}
    rollout.strict_expand_parity = True
    rollout.inject_relation_expand = False
    rollout.expand_inject_max_retry = 1
    rollout._thought_mode = "recap_neutral"
    rollout._history_summaries = []
    rollout._ensure_question_dir = lambda: None
    rollout._sync_sets_from_agent = lambda: None
    rollout._infer_plan_goal = lambda step: None
    rollout._generate_thought = lambda planner_step, action_obj, nonce=None: "Thought: continue."
    rollout._describe_step_context = lambda: ""
    rollout._build_history_prefix = lambda: ""
    rollout._compose_recap_neutral_thought = lambda recap_sentence, nonce=None: "Thought: continue."
    rollout._should_skip_for_prompt_size = lambda **kwargs: False
    rollout._looks_like_prompt_too_long = lambda exc: False
    rollout._next_plan_transition = lambda step: GroundingPlan(
        "ready", "", step["action"], AuthorizationResult(True, "", step["action"]["name"]),
    )
    rollout._commit_predicted_set = PlanRollout._commit_predicted_set.__get__(rollout, PlanRollout)

    plan_steps = [
        {"uid": "s0", "kind": "retrieve", "produces": "S0", "action": {"name": "RetrieveNode", "args": {"keyword": "m.1"}}},
        {"uid": "s1", "kind": "retrieve", "produces": "S1", "action": {"name": "RetrieveNode", "args": {"keyword": "m.2"}}},
    ]

    rollout.run(plan_steps)

    assert "S0" not in rollout.sets
    assert "S1" not in rollout.sets
    action_records = [rec for rec in rollout.records if rec.get("phase") == "action"]
    assert action_records
    assert action_records[0]["err_code"] == "repeated_retrieve"


def test_expand_loop_does_not_stall_on_same_action_when_frontier_changes():
    class _Agent(_SchemaRuntimeAgentFixture):
        def __init__(self):
            self._collapsed_expand_steps = set()
            self.surfaces = {
                "m.1": {
                    "node_id": "m.1",
                    "visible": True,
                    "surface": "relation_groups",
                    "visible_rels": [],
                    "visible_category_ids": ["cat_01"],
                    "expanded_leaf_category_ids": [],
                    "group_key": None,
                    "grouped": None,
                }
            }

        def current_prompt(self):
            return "Question: test"

        def check_action_evidence(self, action, phase="action"):
            return True, ""

        def evidence_frontier(self, *, phase="action", st=None):
            return EvidenceFrontier(question="test question")

        def _visible_relation_surface_for_node(self, node_id, *, phase="action"):
            return copy.deepcopy(self.surfaces[str(node_id)])

    class _Env:
        def __init__(self, agent):
            self.agent = agent
            self.obs = "Question: test"
            self.info = {"phase": "action"}
            self.done = False
            self.expand_calls = 0
            self.hop_calls = 0

        def step(self, action_obj):
            name = str((action_obj or {}).get("name") or "")
            if name == "ExpandSeq":
                self.expand_calls += 1
                if self.expand_calls == 1:
                    self.agent.surfaces["m.1"] = {
                        "node_id": "m.1",
                        "visible": True,
                        "surface": "mixed",
                        "visible_rels": ["rel.partial"],
                        "visible_category_ids": ["cat_01.p02"],
                        "expanded_leaf_category_ids": ["cat_01.p01"],
                        "group_key": None,
                        "grouped": None,
                    }
                elif self.expand_calls == 2:
                    self.agent.surfaces["m.1"] = {
                        "node_id": "m.1",
                        "visible": True,
                        "surface": "relations",
                        "visible_rels": ["rel.target"],
                        "visible_category_ids": [],
                        "expanded_leaf_category_ids": ["cat_01.p02"],
                        "group_key": None,
                        "grouped": None,
                    }
                return (
                    f"Observation: expand {self.expand_calls}",
                    0.0,
                    False,
                    {
                        "err_code": None,
                        "last_action_json": json.dumps(action_obj),
                        "last_observation": f"Observation: expand {self.expand_calls}",
                        "meta": {},
                    },
                )
            if name in {"Hop", "ForwardHop", "ReverseHop"}:
                self.hop_calls += 1
            return (
                "Observation: hop",
                0.0,
                False,
                {
                    "err_code": None,
                    "last_action_json": json.dumps(action_obj),
                    "last_observation": "Observation: hop",
                    "meta": {},
                },
            )

    agent = _Agent()
    env = _Env(agent)
    rollout = PlanRollout.__new__(PlanRollout)
    rollout.agent = agent
    rollout.env = env
    rollout.qid = "q.test"
    rollout.question = "test question"
    rollout.records = []
    rollout.warning_events = []
    rollout.expand_diag_events = []
    rollout.uid_to_set = {}
    rollout.plan_goals = {}
    rollout.sets = {}
    rollout.strict_expand_parity = True
    rollout.inject_relation_expand = True
    rollout.expand_inject_max_retry = 1
    rollout._thought_mode = "recap_neutral"
    rollout._history_summaries = []
    rollout._ensure_question_dir = lambda: None
    rollout._sync_sets_from_agent = lambda: None
    rollout._infer_plan_goal = lambda step: None
    rollout._generate_thought = lambda planner_step, action_obj, nonce=None: "Thought: continue."
    rollout._describe_step_context = lambda: ""
    rollout._build_history_prefix = lambda: ""
    rollout._compose_recap_neutral_thought = lambda recap_sentence, nonce=None: "Thought: continue."
    rollout._should_skip_for_prompt_size = lambda **kwargs: False
    rollout._looks_like_prompt_too_long = lambda exc: False
    rollout._commit_predicted_set = PlanRollout._commit_predicted_set.__get__(rollout, PlanRollout)

    agent.evidence_frontier = lambda **kwargs: EvidenceFrontier(
        question="test question", surfaces_by_node=copy.deepcopy(agent.surfaces),
    )

    def _next_transition(step):
        action = {"name": "Hop", "args": {"src": ["m.1"], "rel": "rel.target", "k": 1}}
        if env.expand_calls < 2:
            expand = {"name": "ExpandSeq", "args": {"steps": [
                {"node_ids": ["m.1"], "category_ids": ["cat_01"]},
            ]}}
            return GroundingPlan("prerequisites", "visibility_expand_required", action,
                                 AuthorizationResult(False, "not_visible", "Hop"), (expand,))
        return GroundingPlan("ready", "", action, AuthorizationResult(True, "", "Hop"))

    rollout._next_plan_transition = _next_transition

    plan_steps = [{"uid": "s0", "kind": "hop", "produces": "S1"}]
    rollout.run(plan_steps)

    assert env.expand_calls == 2
    assert env.hop_calls == 1
    err_codes = [evt.get("err_code") for evt in rollout.warning_events]
    assert "expand_required_but_failed:stalled_progress" not in err_codes


def test_run_emits_warning_on_plan_alignment_failure():
    class _Env:
        def step(self, action_obj):
            return (
                "Observation: mismatch",
                0.0,
                False,
                {
                    "err_code": None,
                    "last_action_json": json.dumps(action_obj),
                    "last_observation": "Observation: mismatch",
                    "meta": {},
                    "meta_status": {"set": "S0", "ok": False, "reason": "value_mismatch"},
                },
            )

    class _Agent(_SchemaRuntimeAgentFixture):
        _collapsed_expand_steps = set()

        def current_prompt(self):
            return "Question: test"

        def check_action_evidence(self, action, phase="action"):
            return True, ""

        def evidence_frontier(self, *, phase="action", st=None):
            return EvidenceFrontier(question="test question")

    rollout = PlanRollout.__new__(PlanRollout)
    rollout.agent = _Agent()
    rollout.env = _Env()
    rollout.qid = "q.test"
    rollout.question = "test question"
    rollout.records = []
    rollout.warning_events = []
    rollout.expand_diag_events = []
    rollout.uid_to_set = {}
    rollout.plan_goals = {}
    rollout.sets = {}
    rollout.strict_expand_parity = False
    rollout.inject_relation_expand = False
    rollout.expand_inject_max_retry = 1
    rollout._thought_mode = "recap_neutral"
    rollout._history_summaries = []
    rollout._ensure_question_dir = lambda: None
    rollout._sync_sets_from_agent = lambda: None
    rollout._infer_plan_goal = lambda step: None
    rollout._generate_thought = lambda planner_step, action_obj, nonce=None: "Thought: continue."
    rollout._describe_step_context = lambda: ""
    rollout._build_history_prefix = lambda: ""
    rollout._compose_recap_neutral_thought = lambda recap_sentence, nonce=None: "Thought: continue."
    rollout._should_skip_for_prompt_size = lambda **kwargs: False
    rollout._looks_like_prompt_too_long = lambda exc: False
    rollout._next_plan_transition = lambda step: GroundingPlan(
        "ready", "",
        {"name": "Filter", "args": {"from_set": "S4", "attr": "overlap", "op": "", "value": ["a", "b", "L", "R"]}},
        AuthorizationResult(True, "", "Filter"),
    )
    rollout._commit_predicted_set = PlanRollout._commit_predicted_set.__get__(rollout, PlanRollout)

    plan_steps = [{"uid": "s5", "kind": "filter", "produces": "S5"}]
    rollout.run(plan_steps)

    err_codes = [evt.get("err_code") for evt in rollout.warning_events]
    assert "plan_alignment_failed:value_mismatch" in err_codes
