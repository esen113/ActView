"""Reuse schema contents, not mutable navigation/execution state."""
import copy
import json
import pickle

import pytest

from tot.protocol.catalog import SchemaBinding, SchemaView
from tot.utils.immutable_json import freeze_json, iter_canonical_json_bytes


def view():
    return SchemaView("S0", "taxonomy", ("test.p",), scope_kind="entity_set", bindings=(
        SchemaBinding("test.p", ("filter", "project"), value_types=("string",), direction="forward"),
    ))


def test_owned_payload_has_identical_wire_and_deepcopy_does_not_walk_it():
    original = {"z": [{"b": 2, "a": "你好"}], "a": [True, None, 1.5]}
    frozen = freeze_json(original)
    assert frozen == original
    assert copy.deepcopy(frozen) is frozen
    assert json.dumps(original, ensure_ascii=False, sort_keys=True) == json.dumps(
        frozen, ensure_ascii=False, sort_keys=True
    )
    original["z"][0]["a"] = "changed"
    original["a"].append(7)
    assert frozen["z"][0]["a"] == "你好" and len(frozen["a"]) == 3
    assert pickle.loads(pickle.dumps(frozen)) == frozen


@pytest.mark.parametrize("mutate", [
    lambda p: p.update({"other": 1}), lambda p: p.__setitem__("bindings", []),
    lambda p: p["bindings"].append({}), lambda p: p["bindings"][0].clear(),
    lambda p: p["bindings"][0]["capabilities"].reverse(),
    lambda p: p["bindings"].__init__([]), lambda p: p.__init__({}),
])
def test_normal_mutators_cannot_change_shared_schema(mutate):
    payload = view().to_state_payload()
    before = json.dumps(payload)
    with pytest.raises(TypeError):
        mutate(payload)
    assert json.dumps(payload) == before


def test_view_restore_fast_path_is_only_for_validated_owned_payload():
    schema = view()
    payload = schema.to_state_payload()
    assert SchemaView.from_dict(payload) is schema
    assert schema.to_state_payload() is payload
    public = schema.to_dict()
    assert type(public) is dict
    public["inventory_complete"] = not public["inventory_complete"]
    with pytest.raises(ValueError, match="digest_mismatch"):
        SchemaView.from_dict(public)
    generic_frozen = freeze_json(public)
    with pytest.raises(ValueError, match="digest_mismatch"):
        SchemaView.from_dict(generic_frozen)
    restored = SchemaView.from_dict(json.loads(json.dumps(payload)))
    assert restored == schema and restored.to_state_payload() == payload


@pytest.mark.parametrize("value", [
    {}, [], None, True, -0.0, 1e-20, 1e20, 10 ** 100,
    {"你好": ["\\\"\n\t", "😀", "\x00", "é", "e\u0301", "\u2028"]},
    {"z": [{"b": 2, "a": -0.0}], "a": [False, None, 1.2345678901234567]},
])
def test_cached_encoding_is_exact_stdlib_bytes(value):
    expected = json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":")).encode("utf-8")
    frozen = freeze_json(value)
    assert b"".join(iter_canonical_json_bytes(value)) == expected
    assert b"".join(iter_canonical_json_bytes(frozen)) == expected
    assert b"".join(iter_canonical_json_bytes(frozen)) == expected


def test_encoding_reuses_only_immutable_bytes_and_rechecks_mutable_neighbors():
    frozen = freeze_json({"field": ["a", "b"]})
    first = next(iter_canonical_json_bytes(frozen))
    assert next(iter_canonical_json_bytes(frozen)) is first
    with pytest.raises(TypeError):
        frozen._canonical_utf8 = b"bad"
    payload = {"view": frozen, "page": [1], "other": {"mutable": True}}
    def check():
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
        actual = b"".join(iter_canonical_json_bytes(payload))
        assert actual == raw
        return actual
    before = check()
    payload["page"].append(2)
    payload["other"]["mutable"] = False
    assert check() != before
    assert pickle.loads(pickle.dumps(frozen)) == frozen


def test_mixed_state_keeps_bulk_encoding_for_mutable_subtrees(monkeypatch):
    schema = freeze_json({"field": ["a", "b"]})
    mutable = {"members": [{"id": str(i)} for i in range(100)]}
    # Repeated leaves in different branches must mark every ancestor, not just
    # the path on which an immutable object was first seen.
    payload = {"a": [schema, mutable], "b": {"view": schema}, "c": [float("inf")]}
    expected = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":")).encode("utf-8")
    paths = {id(payload), id(payload["a"]), id(payload["b"]), id(schema)}
    original_dumps = json.dumps
    calls = []
    def counted(value, *args, **kwargs):
        calls.append(value)
        return original_dumps(value, *args, **kwargs)
    monkeypatch.setattr(json, "dumps", counted)
    assert b"".join(iter_canonical_json_bytes(payload, _frozen_paths=paths)) == expected
    assert sum(value is payload["a"][1] for value in calls) == 1
    assert not any(value is payload["a"][1]["members"][0] for value in calls)
