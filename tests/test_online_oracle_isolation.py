from types import SimpleNamespace

import pytest

from tot.agent.GraphAgent import GraphAgent
from tot.protocol.actions import action_registry
from tot.run import _project_runtime_starting_points


def _validation_agent() -> GraphAgent:
    agent = GraphAgent.__new__(GraphAgent)
    agent.oracle_plan_runtime = False
    agent.set_id_remap = False
    agent.kg_backend = "freebase_sparql"
    agent.enable_count_action = False
    agent._anchor_pool_entries = [
        {"id": "m.alpha", "keyword": "Alpha"},
        {"id": "m.beta", "keyword": "Beta"},
    ]
    agent._last_large_set_gate = lambda _state: (None, None, None)
    return agent


def test_online_plan_metadata_never_changes_execution_parameters():
    agent = GraphAgent.__new__(GraphAgent)
    agent.oracle_plan_runtime = False
    agent.plan_linear = [
        {
            "kind": "filter",
            "filter": {"value_type": "type.datetime"},
        },
        {"kind": "hop", "hop": {"rel": "gold.only.relation"}},
    ]
    agent._plan_step_idx_runtime = 0

    assert not hasattr(agent, "_current_plan_setop_metadata")
    assert agent._plan_forced_keep_relations() == []


def test_relation_filter_is_off_by_default_even_with_ambient_enable(monkeypatch):
    monkeypatch.setenv("TOT_ENABLE_REL_FILTER", "1")

    requested, enabled = GraphAgent._resolve_relation_filter_mode(
        SimpleNamespace()
    )

    assert requested == "off"
    assert enabled is False


@pytest.mark.parametrize("dataset,backend,enabled", [
    ("CWQ", "freebase_sparql", False),
    ("WebQSP", "freebase_sparql", False),
    ("GrailQA", "freebase_sparql", True),
    ("KQAPro", "kqapro", False),
])
@pytest.mark.parametrize("ambient", ["0", "1"])
def test_profile_owns_classset_menu_despite_ambient_override(monkeypatch, dataset, backend, enabled, ambient):
    # Stop just after availability resolution, before any backend construction.
    class AvailabilityResolved(Exception):
        pass

    original_resolve = action_registry.resolve
    def resolve(name):
        if name == "Count":
            raise AvailabilityResolved()
        return original_resolve(name)

    monkeypatch.setenv("TOT_ENABLE_CLASSSET", ambient)
    monkeypatch.setattr(action_registry, "resolve", resolve)
    agent = GraphAgent.__new__(GraphAgent)
    with pytest.raises(AvailabilityResolved):
        GraphAgent.__init__(agent, None, SimpleNamespace(dataset=dataset, kg_backend=backend), "")
    assert agent.enable_classset is enabled


def test_relation_filter_requires_explicit_on_or_inherit(monkeypatch):
    monkeypatch.setenv("TOT_ENABLE_REL_FILTER", "1")

    assert GraphAgent._resolve_relation_filter_mode(
        SimpleNamespace(relation_filter_mode="on")
    ) == ("on", True)
    assert GraphAgent._resolve_relation_filter_mode(
        SimpleNamespace(relation_filter_mode="inherit")
    ) == ("inherit", True)
    assert GraphAgent._resolve_relation_filter_mode(
        SimpleNamespace(relation_filter_mode="off")
    ) == ("off", False)


def test_relation_filter_off_preserves_complete_backend_order():
    agent = GraphAgent.__new__(GraphAgent)
    agent.relation_filter = None
    entries = [
        ("z.relation", "z.relation(2)"),
        ("a.relation", "a.relation(1)"),
        ("m.relation", "m.relation(0)"),
    ]

    assert agent._apply_relation_filter_for_display("m.anchor", entries) == entries


def test_legacy_plan_aware_contract_restores_future_relation_promotion():
    agent = GraphAgent.__new__(GraphAgent)
    agent.oracle_plan_runtime = True
    agent.plan_linear = [
        {"kind": "retrieve", "retrieve": {"anchor_id": "m.alpha"}},
        {"kind": "hop", "hop": {"rel": "people.person.parents"}},
        {"kind": "filter", "filter": {"attr": "people.person.gender"}},
        {"kind": "hop", "hop": {"rel": "people.person.children"}},
    ]
    agent._plan_step_idx_runtime = 1
    agent.relation_filter_future_hops = 0

    assert agent._plan_forced_keep_relations() == [
        "people.person.parents",
        "people.person.children",
    ]


def test_online_consecutive_retrieve_is_authorized_only_by_visible_start_pool():
    agent = _validation_agent()
    state = {
        "last_action": {"name": "RetrieveNode"},
        "retr_phase": "INIT",
        "retrieved_anchors": {"m.alpha": True},
    }

    ok, reason, extra = agent._validate(
        "RetrieveNode", {"keyword": "Beta"}, state
    )
    assert ok is True
    assert reason == ""
    assert extra["visible_anchor_authorized"]["id"] == "m.beta"

    ok, reason, _ = agent._validate(
        "RetrieveNode", {"keyword": "Alpha"}, state
    )
    assert ok is False
    assert reason == "repeated_retrieve"


def test_runtime_control_does_not_reject_visible_set_action_after_retrieve():
    agent = _validation_agent()
    state = {
        "last_action": {"name": "RetrieveNode"},
        "retr_phase": "INIT",
        "retrieved_anchors": {"m.alpha": True, "m.beta": True},
    }

    assert agent._validate_runtime_control(
        "Diff", {"sets": ["S0", "S1"]}, state
    ) is None


def test_starting_point_projection_cannot_carry_gold_operations():
    bundle = {
        "linear": [
            {
                "kind": "retrieve",
                "retrieve": {"anchor_id": "m.alpha", "keyword": "Alpha"},
            },
            {
                "kind": "classset",
                "classset": {"type": "people.person", "label": "person"},
            },
            {
                "kind": "project",
                "project": {"source": "named_entities", "name": "Alpha"},
            },
            {
                "kind": "hop",
                "hop": {"rel": "gold.only.relation", "reverse": True},
            },
            {
                "kind": "filter",
                "filter": {"attr": "secret.attr", "value": "gold"},
            },
        ]
    }

    projected = _project_runtime_starting_points(bundle, {})

    assert projected["anchors"] == [
        {
            "id": "m.alpha",
            "keyword": "Alpha",
            "source": "linked_starting_entity",
        }
    ]
    assert projected["classes"] == [
        {
            "type": "people.person",
            "label": "person",
            "source": "linked_starting_class",
        }
    ]
    assert projected["entities"] == [
        {"name": "Alpha", "source": "linked_starting_entity_name"}
    ]
    serialized = repr(projected)
    assert "gold.only.relation" not in serialized
    assert "secret.attr" not in serialized
    assert "reverse" not in serialized
