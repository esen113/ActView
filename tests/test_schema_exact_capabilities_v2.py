"""One disclosed schema identity exposes its actual scoped bindings once."""
from __future__ import annotations

from tot.ontology.schema_taxonomy import build_schema_taxonomy
from tot.protocol.authorization import authorize
from tot.protocol.catalog import SchemaBinding, SchemaEntry, SchemaNavigator, SchemaView
from tot.protocol.grounding import grounding_planner
from tot.protocol.schema_display import render_schema_frontier
from tests.test_schema_evidence_v2 import evidence, observation


def schema():
    target = SchemaEntry("school.number", ("filter", "order", "project", "hop"),
                         value_types=("type.int",), directions=("forward", "reverse"))
    entries = (target,) + tuple(
        SchemaEntry(f"resource.link{i}", ("filter", "hop", "project"), directions=("forward", "reverse"))
        for i in range(25)
    )
    taxonomy = build_schema_taxonomy(entries, paths={}, provider_id="scoped-capabilities", namespace="fixture")
    bindings = tuple(SchemaBinding(entry.public_id, ("filter", "hop", "project"), direction="forward")
                     for entry in entries[1:]) + (
        SchemaBinding(target.public_id, ("filter", "order", "project"), direction="forward", value_types=("type.int",)),
        SchemaBinding(target.public_id, ("hop",), direction="reverse"),
    )
    view = SchemaView("S0", taxonomy.digest, tuple(entry.public_id for entry in entries), bindings=bindings)
    return taxonomy, view


def test_small_order_surface_discloses_exact_filter_and_project_without_another_expand():
    from tot.agent.GraphAgent import GraphAgent

    taxonomy, view = schema()
    navigator = SchemaNavigator(taxonomy)
    state = navigator.initial_state(view)
    surface = navigator.frontier(view, state)
    assert surface.visible_entry_ids == ("school.number",)
    assert surface.direct_entry_ids == ("school.number",)
    assert surface.bindings == tuple(binding for binding in view.bindings if binding.entry_id == "school.number")
    rendered = "\n".join(render_schema_frontier(surface))
    assert "school.number <type=type.int" in rendered
    assert "capabilities=filter/hop/order/project" in rendered
    assert navigator.next_disclosure(view, state, "school.number", "filter").status == "ready"
    frontier = evidence(surface, question="Which school has number 66?")
    action = {"name": "Filter", "args": {"from_set": "S0", "attr": "school.number", "value": 66,
                                          "op": "==", "value_type": "type.int"}}

    def no_extra_disclosure(_):
        raise AssertionError("already public exact field must not re-expand or read values")

    plan = grounding_planner.plan(action, frontier, catalog_navigator=no_extra_disclosure)
    assert plan.ready and not plan.prerequisites
    assert plan.authorization == authorize(action, frontier)
    agent = GraphAgent.__new__(GraphAgent)
    agent.set_id_remap = False
    agent.question = frontier.question
    agent._obs_entries = [observation([surface], step=1)]
    assert agent.check_action_grounding(plan.next_action, phase="action", st={}) == (True, "")
    # A hidden neighboring predicate is still hidden; entry visibility never
    # expands the whole parent category or authorizes its other members.
    hidden = {"name": "Filter", "args": {**action["args"], "attr": "resource.link0"}}
    assert not authorize(hidden, frontier).allowed
    assert navigator.next_disclosure(view, state, "resource.link0", "filter").status == "expand"


def test_exact_binding_disclosure_does_not_copy_filter_to_reverse_or_another_set():
    taxonomy, view = schema()
    navigator = SchemaNavigator(taxonomy)
    first = navigator.frontier(view, navigator.initial_state(view))
    reverse, = (binding for binding in first.bindings if binding.direction == "reverse")
    assert reverse.capabilities == ("hop",)
    reverse_view = SchemaView("S1", taxonomy.digest, ("school.number",), bindings=(reverse,))
    reverse_surface = navigator.frontier(reverse_view, navigator.initial_state(reverse_view))
    frontier = evidence(first, reverse_surface, question="Which school has number 66?")
    assert authorize({"name": "ReverseHop", "args": {"from_set": "S1", "rel": "school.number"}}, frontier).allowed
    assert not authorize({"name": "ForwardHop", "args": {"from_set": "S1", "rel": "school.number"}}, frontier).allowed
    assert not authorize({"name": "Filter", "args": {"from_set": "S1", "attr": "school.number", "value": 66}}, frontier).allowed
    assert not authorize({"name": "NodeFeature", "args": {"from_set": "S1", "attr": "school.number"}}, frontier).allowed


def test_global_entry_capabilities_do_not_expand_order_only_scope():
    taxonomy, _ = schema()
    view = SchemaView("S0", taxonomy.digest, ("school.number",), bindings=(
        SchemaBinding("school.number", ("order",), direction="forward", value_types=("type.int",)),
    ))
    navigator = SchemaNavigator(taxonomy)
    surface = navigator.frontier(view, navigator.initial_state(view))
    assert surface.entries[0].capabilities == ("order",)
    frontier = evidence(surface, question="Which school has number 66?")
    assert authorize({"name": "OrderBy", "args": {"from_set": "S0", "attr": "school.number"}}, frontier).allowed
    assert not authorize({"name": "Filter", "args": {"from_set": "S0", "attr": "school.number", "value": 66}}, frontier).allowed
