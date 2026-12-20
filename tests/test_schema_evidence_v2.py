from copy import deepcopy
from dataclasses import replace

import pytest

from tot.protocol.actions import action_registry
from tot.protocol.authorization import authorize, authorize_filter_grounding
from tot.protocol.catalog import SchemaBinding, SchemaEntry, SchemaFrontier, SchemaPageCursor
from tot.protocol.evidence import (
    EvidenceFrontier, EvidenceFrontierBuilder, ObservationRecord,
    attest_evidence_frontier, load_evidence_attestation, schema_frontier_observation, feature_read_observation,
)


def surface(kind="entity_set", scope_id="S0", *, field="height", capabilities=("filter", "order", "project"),
            direction="", value_types=("float",), categories=(), next_page="", entries=True):
    entry = SchemaEntry(field, capabilities, label="Public field", aliases=("Field alias",),
                        value_types=value_types, scope_kinds=(kind,), directions=(direction,) if direction else ())
    binding = SchemaBinding(field, capabilities, direction, value_types)
    return SchemaFrontier(
        taxonomy_digest="taxonomy", view_digest="view", state_digest="state",
        visible_category_ids=tuple(categories), visible_entry_ids=(field,) if entries else (),
        direct_entry_ids=(field,) if entries else (), entries=(entry,) if entries else (),
        categories=tuple({"category_id": item, "label": item, "capabilities": list(capabilities),
                          "entry_count": 1, "is_page": item.endswith(("p1", "p2", "p3"))} for item in categories),
        page_cursors=(SchemaPageCursor("group", "group.p1", next_page, ("group.p1",)),) if next_page else (),
        bindings=(binding,) if entries else (), scope_kind=kind, scope_id=scope_id,
    )


def observation(frontiers, *, step=0, compressed=False):
    shown_sets, shown_nodes, shown_catalogs = {}, {}, {}
    for frontier in frontiers:
        row = schema_frontier_observation(frontier)
        target = shown_catalogs if frontier.scope_kind == "catalog" else shown_nodes if frontier.scope_kind == "entity" else shown_sets
        if frontier.scope_id in target:
            old = target[frontier.scope_id]
            old.setdefault("schema_frontiers", []).append(row["schema_frontier"])
        else:
            target[frontier.scope_id] = row
    return ObservationRecord(step, f"O{step}", "{}", "Public schema", compressed=compressed,
                             shown_sets=shown_sets, shown_nodes=shown_nodes, shown_catalogs=shown_catalogs).to_dict()


def evidence(*frontiers, question="Which objects are taller than 2?"):
    return EvidenceFrontierBuilder.from_observation_records(entries=[observation(frontiers)], question=question)


def test_public_projection_keeps_schema_metadata_and_never_field_values():
    raw = surface().to_runtime_dict()
    raw["values"] = ["hidden answer"]
    raw["entries"][0]["examples"] = ["hidden value"]
    projected = schema_frontier_observation(raw, public_scope_id="S3")
    assert projected["display_id"] == "S3"
    assert projected["schema_frontier"]["scope"] == {"kind": "entity_set", "id": "S3"}
    assert projected["schema_frontier"]["entries"][0]["aliases"] == ["Field alias"]
    assert projected["property_types"] == {"height": "float"}
    assert "hidden" not in str(projected)


@pytest.mark.parametrize("name,args", [
    ("Filter", {"from_set": "S0", "attr": "height", "op": ">", "value": "2", "value_type": "float"}),
    ("OrderBy", {"from_set": "S0", "attr": "height", "dir": "DESC"}),
    ("NodeFeature", {"from_set": "S0", "attr": "height"}),
])
def test_exact_disclosed_capability_authorizes_action(name, args):
    result = authorize({"name": name, "args": args}, evidence(surface()))
    assert result.allowed, result
    row = next(row for row in result.requirements if row.get("value") == "height")
    assert row["source"]["scope"] == "entity_set:S0"
    assert row["source"]["value_types"] == ["float"]


def test_legacy_fields_cannot_authorize_hidden_v2_entry_or_missing_capability():
    frontier = evidence(surface(capabilities=("project",)))
    frontier.fields["set:S0"]["height"] = {"kind": "observation"}
    frontier.fields["set:S0"]["hidden"] = {"kind": "observation"}
    for field in ("height", "hidden"):
        result = authorize({"name": "Filter", "args": {"from_set": "S0", "attr": field, "value": "2"}}, frontier)
        assert not result.allowed
        assert result.reason == "setop_attr_not_visible"


def test_same_entry_visible_in_other_set_does_not_authorize_target():
    frontier = evidence(surface(scope_id="S1"), surface(field="weight"))
    result = authorize({"name": "NodeFeature", "args": {"from_set": "S0", "attr": "height"}}, frontier)
    assert not result.allowed


def test_direction_is_part_of_scoped_relation_authority():
    frontier = evidence(surface(field="parent", capabilities=("hop",), direction="forward", value_types=()))
    assert authorize({"name": "ForwardHop", "args": {"from_set": "S0", "rel": "parent"}}, frontier).allowed
    assert not authorize({"name": "ReverseHop", "args": {"from_set": "S0", "rel": "parent"}}, frontier).allowed


def test_every_entity_source_must_disclose_the_relation():
    frontier = evidence(surface("entity", "m.a", field="parent", capabilities=("hop",), direction="forward", value_types=()),
                        surface("entity", "m.b", field="other", capabilities=("hop",), direction="forward", value_types=()))
    result = authorize({"name": "Hop", "args": {"src": ["m.a", "m.b"], "rel": "parent"}}, frontier)
    assert not result.allowed
    assert any("entity:m.b" in path for path in result.unresolved)


def test_compare_preserves_left_and_right_scope_requirements():
    frontier = evidence(surface(scope_id="S1", field="height"), surface(scope_id="S2", field="weight"))
    action = {"name": "Compare", "args": {"left_set": "S1", "right_set": "S2", "left_relation": "height", "right_relation": "weight", "op": ">"}}
    assert authorize(action, frontier).allowed
    action["args"]["right_relation"] = "height"
    assert not authorize(action, frontier).allowed


def test_fact_provenance_can_share_an_entity_handle_without_becoming_entity_schema():
    frontier = evidence(surface(), surface("fact_set", field="qual:date", capabilities=("filter", "qualify", "project"), value_types=("year",)))
    assert set(frontier.schema_frontiers) == {"entity_set:S0", "fact_set:S0"}
    action = {"name": "MatchFact", "args": {"from_set": "S0", "scope": "qualifier", "qualifier_key": "qual:date", "value": "2000", "value_type": "year"}}
    frontier.question = "Which fact dates from 2000?"
    assert authorize(action, frontier).allowed
    action["args"] = {"from_set": "S0", "scope": "attribute", "key": "qual:date", "value": "2000", "value_type": "year"}
    assert not authorize(action, frontier).allowed


def test_classset_uses_public_catalog_and_not_global_class_pool():
    frontier = evidence(surface("catalog", "classes", field="film.film", capabilities=("class_select",), value_types=()))
    assert not frontier.sets
    assert authorize({"name": "ClassSet", "args": {"type": "film.film"}}, frontier).allowed
    frontier.classes["hidden.type"] = {"kind": "observation"}
    assert not authorize({"name": "ClassSet", "args": {"type": "hidden.type"}}, frontier).allowed


def test_expand_catalog_and_current_page_are_authorized_from_same_snapshot():
    first = surface("catalog", "classes", field="film.film", capabilities=("class_select",), value_types=(),
                    categories=("group.p2",), next_page="group.p2")
    next_surface = surface("catalog", "classes", field="film.film", capabilities=("class_select",), value_types=(),
                           categories=("group.p3",), next_page="group.p3")
    records = [observation([first]), observation([next_surface], step=1)]
    frontier = EvidenceFrontierBuilder.from_observation_records(entries=records)
    assert authorize({"name": "Expand", "args": {"catalog_scope": "classes", "category_id": "group.p3"}}, frontier).allowed
    assert not authorize({"name": "Expand", "args": {"catalog_scope": "classes", "category_id": "group.p2"}}, frontier).allowed
    restored = EvidenceFrontierBuilder.from_observation_records(entries=records[:1])
    assert authorize({"name": "Expand", "args": {"catalog_scope": "classes", "category_id": "group.p2"}}, restored).allowed


def test_compressed_observation_cannot_create_schema_authority():
    frontier = EvidenceFrontierBuilder.from_observation_records(entries=[observation([surface()], compressed=True)], visible_set_ids=["S0"])
    assert not frontier.schema_frontiers
    assert not authorize({"name": "OrderBy", "args": {"from_set": "S0", "attr": "height"}}, frontier).allowed


def test_binding_cannot_reveal_entry_absent_from_public_entries():
    raw = surface().to_runtime_dict()
    raw["bindings"][0]["entry_id"] = "hidden"
    with pytest.raises(ValueError, match="binding_not_visible"):
        schema_frontier_observation(raw)


def test_filter_rejects_incompatible_type_and_accepts_disclosed_union_member():
    action = {"name": "Filter", "args": {"from_set": "S0", "attr": "height", "value": "2", "value_type": "string"}}
    assert not authorize(action, evidence(surface())).allowed
    assert authorize(action, evidence(surface(value_types=("float", "string")))).allowed


def test_orderby_requires_public_datatype():
    assert not authorize({"name": "OrderBy", "args": {"from_set": "S0", "attr": "height"}}, evidence(surface(value_types=()))).allowed


@pytest.mark.parametrize("reference", ["common.topic.notable_types", "Field alias"])
def test_resource_filter_uses_disclosed_capability_without_a_primitive_datatype(reference):
    from tot.agent.GraphAgent import GraphAgent
    from tot.protocol.grounding import grounding_planner

    public_surface = surface(field="common.topic.notable_types", capabilities=("filter", "hop", "project"),
                             direction="forward", value_types=())
    frontier = evidence(public_surface, question="Which item is a City?")
    action = {"name": "Filter", "args": {"from_set": "S0", "attr": reference, "op": "==", "value": "City"}}
    decision = authorize(action, frontier)
    assert decision.allowed
    field, = [row for row in decision.requirements if row["kind"] == "field"]
    assert field["source"]["capability"] == "filter"
    assert field["source"]["value_types"] == []
    assert decision.canonical_action["args"]["attr"] == "common.topic.notable_types"
    plan = grounding_planner.plan(action, frontier, catalog_navigator=lambda _: pytest.fail("already disclosed schema must not expand"))
    assert plan.ready and plan.authorization == decision and not plan.prerequisites
    agent = GraphAgent.__new__(GraphAgent)
    agent.set_id_remap = False
    agent.question = frontier.question
    agent._obs_entries = [observation([public_surface], step=1)]
    state = {"sets_meta": {"S0": {"members": ["m.item"], "size": 1}}}
    runtime_plan = agent.offline_grounding_plan(action, st=state)
    assert runtime_plan.ready and not runtime_plan.prerequisites
    assert agent.check_action_grounding(runtime_plan.next_action, phase="action", st=state) == (True, "")
    assert agent._last_action_grounding["canonical_action"] == decision.canonical_action

    hidden_value = deepcopy(action)
    hidden_value["args"]["value"] = "hidden gold value"
    denied = grounding_planner.plan(hidden_value, frontier)
    assert denied.reason == "setop_value_not_visible" and not denied.prerequisites
    assert agent.check_action_grounding(hidden_value, phase="action", st=state) == (False, "setop_value_not_visible")
    assert not authorize({"name": "OrderBy", "args": {"from_set": "S0", "attr": reference}}, frontier).allowed
    typed = deepcopy(action)
    typed["args"]["value_type"] = "type.float"
    assert not authorize(typed, frontier).allowed


def test_resource_relation_capability_cannot_substitute_for_a_filter_capability():
    frontier = evidence(surface(field="resource.link", capabilities=("hop", "project"), direction="forward", value_types=()),
                        question="Which item is a City?")
    action = {"name": "Filter", "args": {"from_set": "S0", "attr": "resource.link", "value": "City"}}
    assert authorize(action, frontier).reason == "setop_attr_not_visible"


@pytest.mark.parametrize("name", ["Union", "Intersect", "Diff"])
def test_set_algebra_requires_no_schema_observation(name):
    frontier = EvidenceFrontier(sets={"S0": {"kind": "observation"}, "S1": {"kind": "observation"}})
    assert authorize({"name": name, "args": {"sets": ["S0", "S1"]}}, frontier).allowed


def test_schema_attestation_roundtrip_preserves_authority_and_ignores_source_ids():
    frontier = evidence(surface())
    loaded = load_evidence_attestation(attest_evidence_frontier(frontier))
    assert loaded.digest == frontier.digest
    action = {"name": "NodeFeature", "args": {"from_set": "S0", "attr": "height"}}
    assert authorize(action, loaded).allowed
    copied = deepcopy(frontier)
    copied.schema_frontiers["entity_set:S0"]["source"]["observation_id"] = "O99"
    assert copied.digest == frontier.digest
    copied.schema_frontiers["entity_set:S0"]["bindings"][0]["capabilities"] = ["filter"]
    assert copied.digest != frontier.digest


def test_filter_facade_and_runtime_share_the_same_authorizer():
    action = {"name": "Filter", "args": {"from_set": "S0", "attr": "height", "op": ">", "value": "2"}}
    frontier = evidence(surface())
    standalone, runtime = authorize_filter_grounding(action, frontier), authorize(action, frontier)
    assert standalone["valid"] == runtime.allowed
    assert tuple(standalone["requirements"]) == runtime.requirements
    requirement, = action_registry.schema_requirements(action["name"], action["args"])
    assert frontier.resolve_schema_requirement(requirement)


def test_public_class_label_and_alias_are_executable_without_global_lookup():
    frontier = evidence(surface("catalog", "classes", field="Q515", capabilities=("class_select",), value_types=()))
    for reference in ("Q515", "Public field", "Field alias"):
        assert authorize({"name": "ClassSet", "args": {"type": reference}}, frontier).allowed
    frontier.classes["hidden label"] = {"kind": "observation"}
    assert not authorize({"name": "ClassSet", "args": {"type": "hidden label"}}, frontier).allowed


def test_public_class_alias_ambiguity_fails_closed_and_exact_id_wins():
    base = surface("catalog", "classes", field="Q515", capabilities=("class_select",), value_types=())
    other = replace(base.entries[0], public_id="Qother", aliases=("Q515", "Field alias"))
    frontier = evidence(replace(base, entries=(*base.entries, other), visible_entry_ids=("Q515", "Qother"),
                                bindings=(*base.bindings, SchemaBinding("Qother", ("class_select",)))))
    for reference in ("Public field", "Field alias"):
        assert not authorize({"name": "ClassSet", "args": {"type": reference}}, frontier).allowed
    result = authorize({"name": "ClassSet", "args": {"type": "Q515"}}, frontier)
    assert result.allowed and result.requirements[0]["source"]["entry_id"] == "Q515"


def test_field_label_is_not_an_implicit_executable_alias():
    frontier = evidence(surface())
    assert not authorize({"name": "NodeFeature", "args": {"from_set": "S0", "attr": "Public field"}}, frontier).allowed
    assert authorize({"name": "NodeFeature", "args": {"from_set": "S0", "attr": "Field alias"}}, frontier).allowed


@pytest.mark.parametrize("status,values", [("complete", []), ("complete", [{"value": 2, "datatype": "quantity", "unit": "metre"}]),
                                         ("incomplete", []), ("failed", [])])
def test_feature_receipt_attestation_preserves_public_completeness_and_types(status, values):
    record = observation([surface()])
    record["shown_sets"]["S0"]["feature_reads"] = {"height": {
        "status": status, "complete": status == "complete", "values": values,
    }}
    frontier = EvidenceFrontierBuilder.from_observation_records(entries=[record])
    loaded = load_evidence_attestation(attest_evidence_frontier(frontier))
    assert loaded.digest == frontier.digest
    receipt = loaded.feature_reads["set:S0"]["height"]
    assert receipt["values"] == values and receipt["status"] == status
    copied = deepcopy(frontier)
    copied.feature_reads["set:S0"]["height"]["source"]["observation_id"] = "O99"
    assert copied.digest == frontier.digest
    copied.feature_reads["set:S0"]["height"]["status"] = "different"
    assert copied.digest != frontier.digest


def test_latest_public_feature_read_outcome_replaces_older_success():
    first = observation([surface()])
    first["shown_sets"]["S0"]["feature_reads"] = {"height": {
        "status": "complete", "complete": True, "values": [{"value": 2, "datatype": "float"}],
    }}
    second = {"observation_id": "O2", "shown_sets": {"S0": {"feature_reads": {"height": {
        "status": "failed", "complete": False, "values": [], "error": "read_failed",
    }}}}}
    frontier = EvidenceFrontierBuilder.from_observation_records(entries=[first, second])
    assert frontier.feature_reads["set:S0"]["height"]["status"] == "failed"
    assert frontier.feature_reads["set:S0"]["height"]["source"]["observation_id"] == "O2"


def _alias_surface(kind="entity_set", scope_id="S0", *, entry_id, alias, capabilities, value_types=()):
    base = surface(kind, scope_id, field=entry_id, capabilities=capabilities, value_types=value_types)
    return replace(base, entries=(replace(base.entries[0], label=alias, aliases=(alias,)),))


def test_filter_type_alias_requires_new_class_evidence_before_canonical_execution():
    field = _alias_surface(entry_id="pred:instance_of", alias="type", capabilities=("filter", "project"), value_types=("entity",))
    action = {"name": "Filter", "args": {"from_set": "S0", "attr": "type", "value": "city"}}
    frontier = evidence(field, question="Which city?")
    frontier.classes["city"] = {"kind": "observation"}
    denied = authorize(action, frontier)
    assert not denied.allowed and denied.reason == "setop_class_not_visible"
    assert denied.canonical_action is None

    classes = _alias_surface("catalog", "classes", entry_id="Q515", alias="city", capabilities=("class_select",))
    frontier = evidence(field, classes, question="Which city?")
    accepted = authorize(action, frontier)
    assert accepted.allowed and accepted.canonical_action == {
        "name": "Filter", "args": {"from_set": "S0", "attr": "pred:instance_of", "value": "Q515"},
    }
    assert accepted.to_dict()["canonical_action"] == accepted.canonical_action
    assert authorize_filter_grounding(action, frontier)["canonical_action"] == accepted.canonical_action
    assert action["args"]["attr"] == "type" and action["args"]["value"] == "city"


def test_name_alias_requires_schema_and_returns_canonical_backend_key():
    action = {"name": "NodeFeature", "args": {"from_set": "S0", "attr": "name"}}
    hidden = EvidenceFrontier(sets={"S0": {"kind": "observation"}})
    assert not authorize(action, hidden).allowed
    field = _alias_surface(entry_id="type.object.name", alias="name", capabilities=("project",), value_types=("string",))
    accepted = authorize(action, evidence(field))
    assert accepted.allowed and accepted.canonical_action["args"]["attr"] == "type.object.name"


def test_relation_alias_has_one_canonical_wire_and_keeps_direction():
    base = surface(field="rel.parent", capabilities=("hop",), direction="reverse", value_types=())
    public = replace(base, entries=(replace(base.entries[0], aliases=("parent",)),))
    action = {"name": "ReverseHop", "args": {"from_set": "S0", "rel": "parent"}}
    result = authorize(action, evidence(public))
    assert result.allowed and result.canonical_action == {
        "name": "Hop", "args": {"from_set": "S0", "rel": "rel.parent", "reverse": True},
    }
    assert action["name"] == "ReverseHop" and action["args"]["rel"] == "parent"


@pytest.mark.parametrize("scope", ["set:S0", "entity:m.a"])
def test_feature_read_resolver_uses_one_canonical_receipt_and_public_request_provenance(scope):
    read = {"requested_field": "name", "status": "complete", "complete": True,
            "values": [{"value": "Alice", "datatype": "string"}]}
    frontier = EvidenceFrontier(feature_reads={scope: {"type.object.name": read}})
    assert frontier.resolve_feature_read(scope, "name") == frontier.resolve_feature_read(scope, "type.object.name") == read
    assert frontier.resolve_feature_read("set:other", "name") is None
    assert frontier.resolve_feature_read(scope, "another alias") is None
    projected = frontier.resolve_feature_read(scope, "name")
    projected["values"][0]["value"] = "Changed"
    assert read["values"][0]["value"] == "Alice"
    loaded = load_evidence_attestation(attest_evidence_frontier(frontier))
    assert loaded.resolve_feature_read(scope, "name") == read and loaded.digest == frontier.digest


def test_feature_read_alias_ambiguity_includes_canonical_key_collisions():
    read = {"status": "failed", "complete": False, "values": [], "requested_field": "name"}
    frontier = EvidenceFrontier(feature_reads={"set:S0": {"name": read, "type.object.name": read}})
    with pytest.raises(ValueError, match="feature_read_reference_ambiguous"):
        frontier.resolve_feature_read("set:S0", "name")
    assert frontier.resolve_feature_read("set:S0", "type.object.name")["status"] == "failed"


@pytest.mark.parametrize("requested", [None, "", " ", [], {}])
def test_feature_read_requested_field_must_be_a_public_nonempty_string(requested):
    with pytest.raises(ValueError, match="feature_read_requested_field_invalid"):
        feature_read_observation({"status": "complete", "complete": True, "values": [], "requested_field": requested})
