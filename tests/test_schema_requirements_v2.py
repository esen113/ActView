"""The action registry owns schema prerequisites, not a benchmark adapter."""

import copy
from dataclasses import FrozenInstanceError

import pytest

from tot.protocol.actions import ActionSchemaError, SchemaRequirement, action_registry


def requirements(name, **args):
    return action_registry.schema_requirements(name, args)


def test_requirement_is_immutable_and_alias_direction_is_canonical():
    args = {"from_set": "S1", "rel": "people.person.children"}
    original = copy.deepcopy(args)
    forward, = action_registry.schema_requirements("ForwardHop", args)
    reverse, = action_registry.schema_requirements("ReverseHop", args)
    assert args == original
    assert forward == SchemaRequirement(
        "relation", "args.rel", "people.person.children", "hop", "entity_set", "S1", "forward"
    )
    assert reverse.direction == "reverse"
    with pytest.raises(FrozenInstanceError):
        reverse.direction = "forward"


def test_entity_scopes_remain_separate_and_deduplicated():
    rows = requirements("Hop", src=["m.a", "m.b", "m.a"], rel="r")
    assert [(row.scope_kind, row.scope_id) for row in rows] == [("entity", "m.a"), ("entity", "m.b")]


@pytest.mark.parametrize("action,capability", [("Filter", "filter"), ("OrderBy", "order"), ("NodeFeature", "project")])
def test_fields_declare_the_operation_not_a_value_probe(action, capability):
    row, = requirements(action, from_set="S0", attr="film.film.runtime")
    assert (row.kind, row.capability, row.entry_id, row.scope_kind, row.scope_id) == (
        "field", capability, "film.film.runtime", "entity_set", "S0"
    )


def test_overlap_is_candidate_then_reference_fields_in_fixed_scope_order():
    args = {
        "dynamic_bounds": {"end_attr": "reference.end", "reference_set": "S7", "start_attr": "reference.start"},
        "value": ["candidate.start", "candidate.end", "reference_interval", "reference_interval"],
        "attr": "overlap", "from_set": "S3",
    }
    rows = action_registry.schema_requirements("Filter", args)
    assert [(row.entry_id, row.scope_id) for row in rows] == [
        ("candidate.start", "S3"), ("candidate.end", "S3"),
        ("reference.start", "S7"), ("reference.end", "S7"),
    ]
    assert all(row.kind == "field" and row.capability == "filter" for row in rows)
    assert rows == action_registry.schema_requirements("Filter", dict(reversed(list(args.items()))))


def test_missing_reference_scope_never_falls_back_to_candidate_scope():
    rows = requirements("Filter", from_set="S0", attr="overlap", value=["a", "b", "lo", "hi"],
                        dynamic_bounds={"start_attr": "ref.start"})
    assert rows[-1].scope_id == ""
    assert rows[-1].scope_kind == "entity_set"


def test_interval_anchor_is_an_entity_scope_not_a_fake_set():
    rows = requirements("Filter", from_set="S0", attr="overlap", value=["a", "b", "lo", "hi"],
                        dynamic_bounds={"anchor_id": "m.event", "start_attr": "ref.start"})
    assert (rows[-1].scope_kind, rows[-1].scope_id) == ("entity", "m.event")


def test_classset_starts_in_public_catalog_without_a_fake_set():
    row, = requirements("ClassSet", type="film.film")
    assert row == SchemaRequirement("class", "args.type", "film.film", "class_select", "catalog", "classes")
    refs = action_registry.all_references({"name": "ClassSet", "args": {"type": "film.film"}})
    assert len(refs) == 1
    assert refs[0].kind == "class"
    assert refs[0].source_catalogs == ("classes",)
    assert refs[0].source_sets == ()
    # A class label colliding with a built-in projection is still a class.
    assert requirements("ClassSet", type="name")[0].entry_id == "name"


def test_instance_of_requires_both_target_field_and_class_without_duplicate_value_reference():
    args = {"from_set": "S0", "attr": "pred:instance_of", "value": "human", "op": "=="}
    rows = action_registry.schema_requirements("Filter", args)
    assert [(row.kind, row.entry_id, row.scope_kind, row.scope_id) for row in rows] == [
        ("field", "pred:instance_of", "entity_set", "S0"), ("class", "human", "catalog", "classes")
    ]
    refs = action_registry.all_references({"name": "Filter", "args": args})
    assert len([ref for ref in refs if ref.kind == "class"]) == 1
    assert not any(ref.kind == "value" for ref in refs)


@pytest.mark.parametrize("scope", ["attribute", "attr"])
def test_matchfact_attribute_is_a_typed_field_filter(scope):
    row, = requirements("MatchFact", from_set="S1", scope=scope, key="attr:height", value="2", value_type="quantity", unit="metre")
    assert row == SchemaRequirement("field", "args.key", "attr:height", "filter", "entity_set", "S1", "", "quantity", "metre")
    read, = requirements("MatchFact", from_set="S1", scope=scope, key="attr:height", output="fact")
    assert read.capability == "project"


@pytest.mark.parametrize("scope", ["attribute", "attr"])
def test_deferred_matchfact_requires_filter_without_an_executable_value(scope):
    descriptor = {"name": "MatchFact", "args": {"from_set": "S0", "scope": scope, "key": "height"},
                  "deferred_value_paths": ["args.value"]}
    original = copy.deepcopy(descriptor)
    requirement, = action_registry.schema_requirements_for(descriptor)
    assert requirement.capability == "filter"
    assert "value" not in descriptor["args"] and descriptor == original
    assert action_registry.schema_requirements("MatchFact", descriptor["args"])[0].capability == "project"
    with pytest.raises(ActionSchemaError, match="semantic_action_materialization_deferred"):
        action_registry.validate_structure(descriptor)


@pytest.mark.parametrize("paths,extra,reason", [
    ("args.value", {}, "deferred_value_paths_invalid"),
    (["args.key"], {}, "deferred_value_path_not_declared"),
    (["args.value"], {"value": "placeholder"}, "deferred_value_already_materialized"),
])
def test_deferred_descriptor_validates_declared_missing_value_arguments(paths, extra, reason):
    with pytest.raises(ActionSchemaError, match=reason):
        action_registry.schema_requirements_for({"name": "MatchFact", "args": {
            "from_set": "S0", "scope": "attribute", "key": "height", **extra,
        }, "deferred_value_paths": paths})


@pytest.mark.parametrize("scope", ["qualifier", "qual"])
def test_matchfact_qualifier_requires_fact_provenance_scope(scope):
    row, = requirements("MatchFact", from_set="S4", scope=scope, qualifier_key="qual:start time", value="2000", value_type="year")
    assert (row.kind, row.capability, row.scope_kind, row.scope_id, row.value_type) == ("qualifier", "filter", "fact_set", "S4", "year")
    reference, = action_registry.schema_references("MatchFact", {
        "from_set": "S4", "scope": scope, "qualifier_key": "qual:start time"
    })
    assert reference.kind == "qualifier"
    assert reference.source_sets == ("S4",)


def test_matchfact_relation_binds_head_and_preserves_reverse_direction():
    row, = requirements("MatchFact", head_set="S1", tail_set="S2", scope="relation", key="rel:parent", direction="backward")
    assert (row.kind, row.capability, row.scope_id, row.direction) == ("relation", "hop", "S1", "reverse")


def test_matchfact_selects_the_executed_alias_not_every_ignored_alias():
    row, = requirements("MatchFact", from_set="S1", scope="attribute", key="attr:height", attr="attr:unused", value="2")
    assert row.entry_id == "attr:height"


@pytest.mark.parametrize("field", ["value", "predicate", "head", "tail", "other"])
def test_public_project_columns_are_not_schema_keys(field):
    assert requirements("Project", from_set="S1", field=field) == ()


def test_project_qualifier_requires_key_but_not_builtin_column():
    row, = requirements("Project", from_set="S3", field="qualifier", qualifier_key="qual:place")
    assert (row.kind, row.capability, row.entry_id, row.scope_kind) == ("qualifier", "qualify", "qual:place", "fact_set")


def test_compare_binds_each_field_to_its_own_side():
    rows = requirements("Compare", left_set="S1", right_set="S2", left_relation="height", right_relation="weight", op=">")
    assert [(row.kind, row.entry_id, row.capability, row.scope_id) for row in rows] == [
        ("field", "height", "filter", "S1"), ("field", "weight", "filter", "S2")
    ]
    assert requirements("Compare", from_set="S4", value="2", value_type="quantity", op=">") == ()


@pytest.mark.parametrize("name,args", [
    ("Union", {"sets": ["S0", "S1"]}), ("Intersect", {"sets": ["S0", "S1"]}),
    ("Diff", {"sets": ["S0", "S1"]}),
    ("Project", {"source": "all_entities"}), ("NodeFeature", {"from_set": "S1", "attr": "id"}),
    ("MatchFact", {"head_set": "S1", "tail_set": "S2", "scope": "relation", "key": "*"}),
])
def test_builtin_operations_have_no_schema_navigation_dependency(name, args):
    assert action_registry.schema_requirements(name, args) == ()


def test_expand_accepts_catalog_scope_and_exposes_it_in_references():
    action = {"name": "Expand", "args": {"catalog_scope": "classes", "category_ids": ["schema.classes.film"]}}
    assert action_registry.validate_structure(action) == action
    reference, = action_registry.all_references(action)
    assert reference.kind == "category" and reference.source_catalogs == ("classes",)
    assert reference.source_sets == () and reference.source_entities == ()


@pytest.mark.parametrize("extra", [{"from_set": "S0"}, {"node_id": "m.a"}, {"node_ids": ["m.a"]}])
def test_expand_cannot_mix_catalog_and_entity_or_set_scopes(extra):
    with pytest.raises(ActionSchemaError, match="expand_scope_must_be_unique"):
        action_registry.validate_structure({"name": "Expand", "args": {
            "catalog_scope": "classes", "category_ids": ["cat"], **extra
        }})


def test_expandseq_validates_and_preserves_each_catalog_scope():
    action = {"name": "ExpandSeq", "args": {"steps": [
        {"catalog_scope": "classes", "category_ids": ["cat"]},
        {"from_set": "S0", "category_ids": ["field.cat"]},
    ]}}
    assert action_registry.validate_structure(action) == action
    categories = [ref for ref in action_registry.all_references(action) if ref.kind == "category"]
    assert categories[0].source_catalogs == ("classes",)
    assert categories[1].source_catalogs == ()
    assert categories[1].source_sets == ("S0",)
    action["args"]["steps"][0]["from_set"] = "S0"
    with pytest.raises(ActionSchemaError, match="expand_scope_must_be_unique"):
        action_registry.validate_structure(action)


def test_explicit_path_reverse_is_part_of_the_requirement():
    row, = requirements("PathHop", from_set="S0", path={"op": "inverse", "item": {"rel": "parent"}})
    assert row.direction == "reverse"
    assert row.entry_id == "parent"


def test_schema_references_are_derived_from_the_one_requirement_owner(monkeypatch):
    row = SchemaRequirement("field", "args.attr", "field", "filter", "entity_set", "S0")
    monkeypatch.setattr(action_registry, "schema_requirements", lambda _name, _args: (row,))
    reference, = action_registry.schema_references("Filter", {})
    assert (reference.kind, reference.path, reference.value, reference.source_sets) == ("field", "args.attr", "field", ("S0",))


@pytest.mark.parametrize("action,key", [("NodeFeature", "attr"), ("Project", "field"), ("Filter", "attr")])
@pytest.mark.parametrize("name", ["name", "label"])
def test_name_and_label_require_disclosed_provider_schema(action, key, name):
    row, = requirements(action, from_set="S0", **{key: name})
    assert row.entry_id == name and row.kind == "field"


def test_schema_binding_recompiles_class_dependency_after_field_alias_resolution():
    action = {"name": "Filter", "args": {"from_set": "S0", "attr": "type", "value": "city"}}
    seen = []
    def public_binding(requirement):
        seen.append((requirement.kind, requirement.entry_id))
        return {"entry_id": {"type": "pred:instance_of", "city": "Q515"}.get(requirement.entry_id, requirement.entry_id)}
    bound = action_registry.bind_schema_references(action, public_binding)
    assert bound["args"] == {"from_set": "S0", "attr": "pred:instance_of", "value": "Q515"}
    assert ("class", "city") in seen
    assert action["args"]["attr"] == "type" and action["args"]["value"] == "city"


def test_schema_binding_replaces_nested_paths_and_preserves_interval_tuple():
    rename = lambda req: {"entry_id": {"start": "field.start", "end": "field.end", "parent": "rel.parent"}.get(req.entry_id, req.entry_id)}
    overlap = {"name": "Filter", "args": {"from_set": "S0", "attr": "overlap", "value": ("start", "end", "2000", "2001")}}
    assert action_registry.bind_schema_references(overlap, rename)["args"]["value"] == ("field.start", "field.end", "2000", "2001")
    path = {"name": "PathHop", "args": {"from_set": "S0", "path": {"op": "inverse", "item": {"rel": "parent"}}}}
    assert action_registry.bind_schema_references(path, rename)["args"]["path"]["item"]["rel"] == "rel.parent"


def test_schema_binding_never_borrows_one_scopes_alias_for_another():
    action = {"name": "Hop", "args": {"src": ["m.a", "m.b"], "rel": "parent"}}
    partial = action_registry.bind_schema_references(action, lambda req: {"entry_id": "rel.parent"} if req.scope_id == "m.a" else None)
    assert partial["args"]["rel"] == "parent"
    with pytest.raises(ActionSchemaError, match="schema_binding_scope_conflict"):
        action_registry.bind_schema_references(action, lambda req: {"entry_id": "rel." + req.scope_id})


def test_schema_binding_rejects_cycles_without_a_hardcoded_iteration_budget():
    with pytest.raises(ActionSchemaError, match="schema_binding_cycle"):
        action_registry.bind_schema_references({"name": "NodeFeature", "args": {"from_set": "S0", "attr": "a"}},
                                              lambda req: {"entry_id": {"a": "b", "b": "a"}[req.entry_id]})
