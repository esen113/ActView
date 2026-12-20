import copy

import pytest

from tot.protocol.namespace import NamespaceError, SetNamespace, bind_public_handle


def test_namespace_lowering_does_not_mutate_wire_action():
    state = {
        "set_display_to_internal": {"S0": "__auto_set_0", "S1": "__auto_set_1"},
        "set_internal_to_display": {"__auto_set_0": "S0", "__auto_set_1": "S1"},
    }
    namespace = SetNamespace.from_state(state)
    wire = {
        "name": "MatchFact",
        "args": {
            "head_set": "S0",
            "tail_set": "S1",
            "key": "rel:cast member",
            "value": "S0",
        },
    }
    frozen = copy.deepcopy(wire)

    execution = namespace.lower_wire_action(wire)

    assert wire == frozen
    assert execution["args"]["head_set"] == "__auto_set_0"
    assert execution["args"]["tail_set"] == "__auto_set_1"
    assert execution["args"]["value"] == "S0"
    assert namespace.render_execution_action(execution) == wire


def test_namespace_is_bijective_and_unknown_handles_fail_closed():
    with pytest.raises(NamespaceError, match="namespace_not_bijective"):
        SetNamespace({"S0": "I0"}, {"I0": "S1"}).validate()
    namespace = SetNamespace({"S0": "I0"}, {"I0": "S0"})
    with pytest.raises(NamespaceError, match="unknown_set_id"):
        namespace.to_internal("S9")


def test_bind_public_handle_preserves_existing_allocation():
    state = {
        "set_display_to_internal": {},
        "set_internal_to_display": {},
        "next_set_display_idx": 0,
    }
    assert bind_public_handle(state, "I0") == "S0"
    assert bind_public_handle(state, "I0") == "S0"
    assert bind_public_handle(state, "I1") == "S1"


def test_render_is_idempotent_for_already_public_handles_and_nested_refs():
    namespace = SetNamespace.from_state(
        {
            "set_internal_to_display": {
                "__auto_set_0": "S0",
                "__auto_set_1": "S1",
            }
        }
    )
    action = {
        "name": "ExpandSeq",
        "args": {
            "steps": [
                {"from_set": "__auto_set_0", "category_ids": ["cat_01"]},
                {"from_set": "S1", "category_ids": ["cat_02"]},
            ]
        },
    }

    rendered = namespace.render_execution_action(action)

    assert rendered["args"]["steps"] == [
        {"from_set": "S0", "category_ids": ["cat_01"]},
        {"from_set": "S1", "category_ids": ["cat_02"]},
    ]


@pytest.mark.parametrize(
    "wire",
    [
        {"name": "SetView", "args": {"set": "S1", "mode": "compress"}},
        {
            "name": "SelectSetBuckets",
            "args": {"set": "S1", "bucket_ids": ["bucket_01"]},
        },
    ],
)
def test_large_set_control_actions_share_the_set_namespace(wire):
    namespace = SetNamespace.from_state(
        {
            "set_display_to_internal": {"S1": "__auto_set_1"},
            "set_internal_to_display": {"__auto_set_1": "S1"},
        }
    )
    frozen = copy.deepcopy(wire)

    execution = namespace.lower_wire_action(wire)

    assert execution["args"]["set"] == "__auto_set_1"
    assert wire == frozen
    assert namespace.render_execution_action(execution) == wire


def test_public_boundary_identity_is_owned_by_namespace():
    namespace = SetNamespace(
        {"S0": "__auto_set_0"},
        {"__auto_set_0": "S0"},
        branch_id="B3",
    )

    assert namespace.to_public_or_identity("__auto_set_0") == "S0"
    assert namespace.to_public_or_identity("S9") == "S9"
    assert namespace.to_dict()["mapping_digest"] == namespace.mapping_digest()
    assert namespace.to_dict()["digest"] == namespace.digest()


def test_structured_metadata_rendering_maps_only_exact_handle_atoms():
    namespace = SetNamespace(
        {"S2": "__auto_set_2", "S5": "__auto_set_5"},
        {"__auto_set_2": "S2", "__auto_set_5": "S5"},
    )

    assert namespace.render_public_metadata(
        {
            "sets": ["__auto_set_2", "__auto_set_5"],
            "label": "literal __auto_set_2 text",
        }
    ) == {
        "sets": ["S2", "S5"],
        "label": "literal __auto_set_2 text",
    }
