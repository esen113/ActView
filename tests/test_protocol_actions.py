import copy
import json

import pytest

from tot.protocol.actions import ActionSchemaError, action_registry


@pytest.mark.parametrize("action", [
    {"name": "Expand", "args": {"from_set": "S0", "refresh": True}},
    {"name": "Expand", "args": {"from_set": "S0", "category_labels": ["People"], "refresh": True}},
    {"name": "ExpandSeq", "args": {"steps": [{"from_set": "S0", "refresh": True}]}},
])
def test_removed_menu_refresh_is_rejected_by_the_shared_action_registry(action):
    with pytest.raises(ActionSchemaError, match="refresh"):
        action_registry.validate_structure(action)


@pytest.mark.parametrize("name", ["Compare", "MatchFact"])
def test_quantity_unit_policy_is_a_validated_public_operator(name):
    action = {"name": name, "args": {"from_set": "S0", "value": "5 minute", "unit_policy": "same_unit"}}
    if name == "MatchFact":
        action["args"]["scope"] = "attribute"
    assert action_registry.validate_structure(action) == action
    refs = action_registry.all_references(action)
    assert any(ref.kind == "operator" and ref.path == "args.unit_policy" and ref.value == "same_unit" for ref in refs)
    action["args"]["unit_policy"] = "ignore_unknown_units"
    with pytest.raises(ActionSchemaError, match="quantity_unit_policy_invalid"):
        action_registry.validate_structure(action)


def test_registry_canonicalizes_hop_alias_without_mutating_wire_action():
    wire = {"name": "ReverseHop", "args": {"from_set": "S0", "rel": "r", "k": 1}}
    original = copy.deepcopy(wire)

    canonical = action_registry.canonicalize(wire)

    assert wire == original
    assert canonical == {
        "name": "Hop",
        "args": {"from_set": "S0", "rel": "r", "k": 1, "reverse": True},
    }


def test_registry_freezes_only_public_wire_fields_without_changing_alias():
    planner_action = {
        "name": "RetrieveNode",
        "args": {"keyword": "m.anchor"},
        "_display_keyword": "Readable Anchor",
    }

    wire = action_registry.wire_copy(planner_action)

    assert wire == {
        "name": "RetrieveNode",
        "args": {"keyword": "m.anchor"},
    }
    assert planner_action["_display_keyword"] == "Readable Anchor"

    reverse = action_registry.wire_copy(
        {
            "name": "ReverseHop",
            "args": {"from_set": "S0", "rel": "r", "k": 1},
        }
    )
    assert reverse["name"] == "ReverseHop"
    assert "reverse" not in reverse["args"]


def test_registry_wire_copy_normalizes_nested_tuples_before_json_roundtrip():
    planner_action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "overlap",
            "value": ("candidate.from", "candidate.to", "1990", "2000"),
            "overlap_ops": ("<", ">"),
            "dynamic_bounds": {
                "reference_set": "S1",
                "anchor_id": "m.event",
            },
        },
        "_private_metadata": object(),
    }
    original_args = copy.deepcopy(planner_action["args"])

    wire = action_registry.wire_copy(planner_action)
    json_replayed = json.loads(json.dumps({"name": "Filter", "args": original_args}, allow_nan=False))

    assert wire == json_replayed == action_registry.wire_copy(json_replayed)
    assert wire["args"]["value"] == ["candidate.from", "candidate.to", "1990", "2000"]
    assert wire["args"]["overlap_ops"] == ["<", ">"]
    assert action_registry.validate_structure(wire) == action_registry.validate_structure(json_replayed)
    assert planner_action["args"] == original_args
    assert "_private_metadata" not in wire


def test_registry_wire_copy_normalizes_tuples_inside_arrays_and_objects():
    action = {"name": "Finish", "args": {"final answer": ([{"nested": ("a", ("b",))}],)}}

    wire = action_registry.wire_copy(action)

    assert wire == json.loads(json.dumps(action, allow_nan=False))
    assert wire["args"]["final answer"] == [[{"nested": ["a", ["b"]]}]]
    assert action["args"]["final answer"][0][0]["nested"] == ("a", ("b",))


def test_registry_wire_copy_preserves_alias_and_detaches_nested_json_arrays():
    action = {"name": "ReverseHop", "args": {"src": ("m.a", "m.b"), "rel": "r", "k": 1}}

    wire = action_registry.wire_copy(action)

    assert wire == {"name": "ReverseHop", "args": {"src": ["m.a", "m.b"], "rel": "r", "k": 1}}
    assert "reverse" not in wire["args"]
    assert action_registry.canonicalize(wire)["args"]["reverse"] is True
    wire["args"]["src"].append("m.c")
    assert action["args"]["src"] == ("m.a", "m.b")


def test_registry_wire_copy_keeps_standard_json_values_unchanged_without_aliasing():
    action = {
        "name": "Finish",
        "args": {"final answer": [None, True, False, 0, -4, 1.25, "字符", {"nested": ["x"]}]},
    }
    original = copy.deepcopy(action)

    wire = action_registry.wire_copy(action)

    assert wire == action == json.loads(json.dumps(action, allow_nan=False))
    wire["args"]["final answer"][-1]["nested"].append("y")
    assert action == original


@pytest.mark.parametrize(
    "value",
    [
        {"not", "an array"},
        frozenset({"not an array"}),
        b"not a JSON string",
        object(),
        float("nan"),
        float("inf"),
        float("-inf"),
        {1: "not a string key"},
        {None: "not a string key"},
        ({"nested": [object()]},),
    ],
)
def test_registry_wire_copy_rejects_non_json_public_values(value):
    with pytest.raises(ActionSchemaError, match="action_wire_not_json"):
        action_registry.wire_copy({"name": "Finish", "args": {"final answer": value}})


def test_registry_wire_copy_rejects_cycles_but_allows_shared_json_containers():
    shared = ["answer"]
    action = {"name": "Finish", "args": {"final answer": [shared, shared]}}
    assert action_registry.wire_copy(action) == action
    shared.append(shared)

    with pytest.raises(ActionSchemaError, match="action_wire_not_json:.*:circular_reference"):
        action_registry.wire_copy(action)


def test_registry_extracts_nested_overlap_and_expandseq_set_references():
    overlap = {
        "name": "Filter",
        "args": {
            "from_set": "S4",
            "attr": "overlap",
            "value": ["candidate.from", "candidate.to", "reference_interval", "reference_interval"],
            "dynamic_bounds": {
                "reference_set": "S0",
                "anchor_id": "m.event",
                "start_attr": "event.start",
                "end_attr": "event.end",
            },
        },
    }
    refs = action_registry.all_references(overlap)
    assert {(ref.path, ref.value) for ref in refs if ref.kind == "set"} == {
        ("args.from_set", "S4"),
        ("args.dynamic_bounds.reference_set", "S0"),
    }
    assert {(ref.path, ref.value) for ref in refs if ref.kind == "field"} >= {
        ("args.value[0]", "candidate.from"),
        ("args.value[1]", "candidate.to"),
        ("args.dynamic_bounds.start_attr", "event.start"),
        ("args.dynamic_bounds.end_attr", "event.end"),
    }

    expand = {
        "name": "ExpandSeq",
        "args": {"steps": [{"from_set": "S0", "category_ids": ["cat_01"]}]},
    }
    assert [(ref.path, ref.value) for ref in action_registry.set_references("ExpandSeq", expand["args"])] == [
        ("args.steps[0].from_set", "S0")
    ]


def test_overlap_schema_navigation_skips_the_builtin_operator_field():
    rows = action_registry.schema_requirements(
        "Filter",
        {
            "from_set": "S4",
            "attr": "overlap",
            "value": ["candidate.from", "candidate.to", "lo", "hi"],
        },
    )
    assert [(row.entry_id, row.scope_id) for row in rows] == [
        ("candidate.from", "S4"),
        ("candidate.to", "S4"),
    ]

def test_registry_extracts_entity_scoped_hop_feature_and_expand_references():
    hop = action_registry.all_references(
        {
            "name": "ForwardHop",
            "args": {"src": ["m.a"], "rel": "rel:visible", "k": 1},
        }
    )
    assert ("entity", "args.src[0]", "m.a") in {
        (ref.kind, ref.path, ref.value) for ref in hop
    }
    relation = next(ref for ref in hop if ref.kind == "relation")
    assert relation.source_entities == ("m.a",)

    feature = action_registry.all_references(
        {
            "name": "NodeFeature",
            "args": {"ids": ["m.a"], "attr": "field:visible"},
        }
    )
    field = next(ref for ref in feature if ref.kind == "field")
    assert field.source_entities == ("m.a",)

    expand = action_registry.all_references(
        {
            "name": "ExpandSeq",
            "args": {
                "steps": [
                    {"node_ids": ["m.a"], "category_ids": ["cat_01"]}
                ]
            },
        }
    )
    assert {
        (ref.kind, ref.path, ref.value) for ref in expand
    } >= {
        ("entity", "args.steps[0].node_ids[0]", "m.a"),
        ("category", "args.steps[0].category_ids[0]", "cat_01"),
    }
    category = next(ref for ref in expand if ref.kind == "category")
    assert category.source_entities == ("m.a",)


def test_expandseq_category_is_scoped_to_its_own_source_set():
    refs = action_registry.all_references(
        {
            "name": "ExpandSeq",
            "args": {
                "steps": [
                    {"from_set": "S0", "category_ids": ["cat_01"]},
                    {"from_set": "S1", "category_ids": ["cat_02"]},
                ]
            },
        }
    )

    categories = {
        ref.value: ref.source_sets
        for ref in refs
        if ref.kind == "category"
    }
    assert categories == {"cat_01": ("S0",), "cat_02": ("S1",)}


def test_registry_binds_kqapro_qualifier_to_fact_handle():
    refs = action_registry.schema_references(
        "MatchFact",
        {
            "from_set": "S4",
            "scope": "qualifier",
            "qualifier_key": "qual:start time",
        },
    )
    qualifier = next(ref for ref in refs if ref.value == "qual:start time")
    assert qualifier.source_sets == ("S4",)


def test_registry_owns_ordered_schema_keys_and_source_requirements():
    args = {
        "left_set": "S1",
        "right_set": "S2",
        "left_relation": "quantity:height",
        "right_relation": "quantity:weight",
        "operator": ">",
    }

    assert action_registry.schema_keys("Compare", args) == [
        "quantity:height",
        "quantity:weight",
    ]
    assert [(row.entry_id, row.scope_id) for row in action_registry.schema_requirements("Compare", args)] == [
        ("quantity:height", "S1"),
        ("quantity:weight", "S2"),
    ]


def test_registry_remaps_only_declared_set_references():
    args = {
        "head_set": "S0",
        "tail_set": "S1",
        "key": "rel:x",
        "value": "S0",
    }
    mapped = action_registry.remap_set_references(
        "MatchFact", args, lambda value: {"S0": "I0", "S1": "I1"}.get(value)
    )
    assert mapped["head_set"] == "I0"
    assert mapped["tail_set"] == "I1"
    assert mapped["value"] == "S0"

    with pytest.raises(ActionSchemaError, match="unknown_set_id:S9"):
        action_registry.remap_set_references("Project", {"from_set": "S9"}, lambda _value: None)


def test_registry_validates_structure_and_kqapro_extended_arguments():
    action = {
        "name": "MatchFact",
        "args": {
            "from_set": "S0",
            "scope": "qualifier",
            "qualifier_key": "qual:start time",
            "value": "1999",
            "value_type": "date",
            "direction": "forward",
            "output": "fact",
        },
    }

    assert action_registry.validate_structure(action) == action
    refs = {
        (reference.kind, reference.path, str(reference.value))
        for reference in action_registry.all_references(action)
    }
    assert ("qualifier", "args.qualifier_key", "qual:start time") in refs
    assert ("datatype", "args.value_type", "date") in refs
    assert ("operator", "args.direction", "forward") in refs

    with pytest.raises(ActionSchemaError, match="action_unknown_argument"):
        action_registry.validate_structure(
            {"name": "Count", "args": {"from_set": "S0", "hidden": 1}}
        )
    with pytest.raises(ActionSchemaError, match="action_missing_argument"):
        action_registry.validate_structure({"name": "NodeFeature", "args": {"from_set": "S0"}})


def test_registry_owns_nested_filter_argument_schema():
    with pytest.raises(ActionSchemaError, match="action_nested_argument_not_mapping"):
        action_registry.validate_structure(
            {
                "name": "Filter",
                "args": {
                    "from_set": "S0",
                    "attr": "overlap",
                    "value": ["a", "b", "c", "d"],
                    "dynamic_bounds": "hidden",
                },
            }
        )
    with pytest.raises(ActionSchemaError, match="action_nested_unknown_argument"):
        action_registry.validate_structure(
            {
                "name": "Filter",
                "args": {
                    "from_set": "S0",
                    "attr": "overlap",
                    "value": ["a", "b", "c", "d"],
                    "dynamic_bounds": {
                        "anchor_id": "m.a",
                        "resolved_value": "hidden",
                    },
                },
            }
        )


def test_registry_extracts_class_bucket_and_finish_answer_references():
    class_refs = action_registry.all_references(
        {"name": "ClassSet", "args": {"type": "people.person"}}
    )
    bucket_refs = action_registry.all_references(
        {
            "name": "SelectSetBuckets",
            "args": {"set": "S0", "bucket_ids": ["tb_01"]},
        }
    )
    finish_refs = action_registry.all_references(
        {"name": "Finish", "args": {"final answer": ["A, B", "C"]}}
    )

    assert [(ref.kind, ref.value) for ref in class_refs] == [
        ("class", "people.person")
    ]
    assert any(ref.kind == "bucket" and ref.value == "tb_01" for ref in bucket_refs)
    assert any(ref.kind == "answer" and ref.value == ["A, B", "C"] for ref in finish_refs)


@pytest.mark.parametrize(
    ("steps", "reason"),
    [
        ([], "expandseq_steps_invalid"),
        (["cat_01"], "expandseq_step_not_mapping"),
        ([{"from_set": "S0", "category_ids": ["cat_01"], "hidden": 1}], "expandseq_step_unknown_argument"),
        ([{"category_ids": ["cat_01"]}], "expandseq_step_missing_target"),
        ([{"from_set": "S0"}], "expandseq_step_missing_category"),
    ],
)
def test_registry_validates_expandseq_substeps(steps, reason):
    with pytest.raises(ActionSchemaError, match=reason):
        action_registry.validate_structure(
            {"name": "ExpandSeq", "args": {"steps": steps}}
        )


def test_typed_action_family_is_derived_from_registry_capability():
    assert action_registry.names_for_capability("typed_actions") == (
        "Aggregate",
        "Compare",
        "Derive",
        "Join",
        "MatchFact",
        "PathHop",
        "Project",
    )


def test_registry_owns_stable_public_prompt_action_order():
    assert action_registry.render_allowed_names(
        include_typed=False,
        include_classset=False,
    ) == (
        "RetrieveNode | ForwardHop | ReverseHop | NodeFeature | Filter | "
        "OrderBy | TopK | Union | Intersect | Diff | SetView | "
        "SelectSetBuckets | Expand | ExpandSeq | Finish"
    )
    assert action_registry.render_allowed_names(
        include_typed=True,
        include_classset=True,
    ).endswith(
        "PathHop | Project | MatchFact | Compare | Derive | Join | Aggregate | "
        "ClassSet | Count | Finish"
    )


@pytest.mark.parametrize(
    "action",
    [
        {
            "name": "Project",
            "args": {"from_set": "S5", "relation": "wdt:P1082"},
        },
        {
            "name": "Join",
            "args": {
                "left_set": "S2",
                "input_sets": ["S3"],
                "mode": "require_nonempty",
            },
        },
        {
            "name": "Aggregate",
            "args": {"input_sets": ["S0", "S1"], "op": "all_nonempty"},
        },
        {
            "name": "Compare",
            "args": {
                "left_set": "S0",
                "right_set": "S1",
                "op": "==",
                "output": "boolean",
            },
        },
    ],
)
def test_registry_accepts_wikidata_compiler_and_prompt_wire_shapes(action):
    assert action_registry.validate_structure(action) == action


def test_registry_extracts_wikidata_project_and_multi_input_set_references():
    project_refs = action_registry.all_references(
        {
            "name": "Project",
            "args": {"from_set": "S5", "relation": "wdt:P1082"},
        }
    )
    aggregate_refs = action_registry.all_references(
        {
            "name": "Aggregate",
            "args": {"input_sets": ["S0", "S1"], "op": "all_nonempty"},
        }
    )

    assert ("relation", "args.relation", "wdt:P1082") in {
        (ref.kind, ref.path, ref.value) for ref in project_refs
    }
    assert {(ref.path, ref.value) for ref in aggregate_refs if ref.kind == "set"} == {
        ("args.input_sets[0]", "S0"),
        ("args.input_sets[1]", "S1"),
    }


def test_registry_parser_owns_registered_bare_action_wrappers():
    repairs = []

    parsed = action_registry.parse_wire(
        '{"Compare":{"left_set":"S0","right_set":"S1","op":">"}}',
        on_repair=repairs.append,
    )

    assert parsed == {
        "name": "Compare",
        "args": {"left_set": "S0", "right_set": "S1", "op": ">"},
    }
    assert repairs == ["healed bare action wrapper for Compare"]


def test_registry_parser_preserves_alias_and_never_mutates_dict_input():
    raw = {
        "name": "ReverseHop",
        "args": {"from_set": "S0", "rel": "rel:x", "k": 1},
    }
    original = copy.deepcopy(raw)

    parsed = action_registry.parse_wire(raw)

    assert parsed == original
    assert raw == original
    assert parsed is not raw
    assert parsed["args"] is not raw["args"]


def test_registry_parser_does_not_accept_unknown_bare_wrapper():
    with pytest.raises(ValueError, match="Action JSON missing 'name'"):
        action_registry.parse_wire('{"NotRegistered":{"x":1}}')
