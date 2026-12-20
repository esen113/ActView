from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from tot.agent.fb_graph_funcs import FBGraphFuncs
from tot.agent.catalog_provider import schema_inventory_for_backend, schema_taxonomy_for_backend
from tot.agent.kqapro_graph_funcs import KQAProGraphFuncs
from tot.agent.schema_catalog_provider_v2 import kqapro_schema_inventory
from tot.agent.stage_detector import StageDetectorSteps, _backend_expr_fingerprint, attest_meta
from tot.protocol.catalog import SchemaScope
from tot.utils.immutable_json import is_frozen_json


@pytest.fixture
def graph():
    return KQAProGraphFuncs(kb_data={
        "concepts": {"Q10": {"name": "Person", "instanceOf": []}},
        "entities": {
            "Q1": {"name": "Shared", "instanceOf": ["Q10"], "attributes": [
                {"key": "date of birth", "value": {"type": "year", "value": 1960},
                 "qualifiers": {"point in time": [{"type": "year", "value": 2000}]}},
            ], "relations": [{"predicate": "spouse", "object": "Q2", "direction": "forward",
                                "qualifiers": {"point in time": [{"type": "year", "value": 1999}]}}]},
            "Q2": {"name": "Shared", "instanceOf": ["Q10"], "attributes": [
                {"key": "date of birth", "value": {"type": "date", "value": "1970/1/2"}, "qualifiers": {}},
            ], "relations": [
                {"predicate": "spouse", "object": "Q1", "direction": "backward", "qualifiers": {}},
                {"predicate": "spouse", "object": "Q3", "direction": "forward",
                 "qualifiers": {"point in time": [{"type": "year", "value": 2001}]}},
            ]},
            "Q3": {"name": "Other", "instanceOf": ["Q10"], "attributes": [], "relations": []},
        },
    })


def test_kqa_retrieval_snapshot_keeps_all_members_and_existing_setops(graph):
    expr = graph.retrieval_result_expr(["Q2", "Q1", "Q2"], {})
    assert is_frozen_json(expr) and copy.deepcopy(expr) is expr
    assert expr["op"] == "snapshot" and expr["items"] == ["Q1", "Q2"]
    assert graph.count_backend_expr(expr)["value"] == 2
    assert graph.backend_expr_membership(expr, ["Q1", "Q2", "Q404"])["matched_ids"] == ["Q1", "Q2"]
    filtered = graph.execute_setop_expr("Filter", {
        "attr": "attr:date of birth", "op": "=", "value": {"type": "year", "value": 1960},
    }, [expr])
    assert filtered["members"] == ["Q1"]
    assert graph.complete_result_snapshot(expr)["items"] == ["Q1", "Q2"]


def test_kqa_schema_summary_equals_full_fact_union_without_repeated_fact_reads(graph):
    scope = SchemaScope("entity_set", "S1")
    reference = SimpleNamespace(**{key: value for key, value in vars(graph).items()})
    reference.canonical_id = graph.canonical_id
    reference.frozen_relation_inventory = graph.frozen_relation_inventory
    expected = kqapro_schema_inventory(reference, scope=scope, member_ids=("Q1", "Q2"), member_ids_complete=True)
    actual = kqapro_schema_inventory(graph, scope=scope, member_ids=("Q1", "Q2"), member_ids_complete=True)
    assert actual == expected
    assert "qual:point in time" not in actual.reachable_entry_ids

    class UnreadableFacts(dict):
        def __getitem__(self, key):
            pytest.fail("cached entity schema must not scan its facts again")

        def get(self, key, default=None):
            pytest.fail("cached entity schema must not scan its facts again")

    graph._facts = UnreadableFacts(graph._facts)
    again = kqapro_schema_inventory(graph, scope=scope, member_ids=("Q2", "Q1"), member_ids_complete=True)
    assert again == expected


def test_kqa_retrieval_rejects_unknown_members(graph):
    with pytest.raises(ValueError, match="unknown_member"):
        graph.retrieval_result_expr(["Q404"], {})


def test_kqa_primitive_hops_reuse_relation_matching_and_keep_last_edge_witnesses(graph):
    source = graph.retrieval_result_expr(["Q1"], {})
    hop = {"op": "hop", "src_expr": source, "rel": "rel:spouse", "k": 1}
    first = graph.complete_result_snapshot(hop)
    assert first["items"] == ["Q2"]
    assert first["item_facts"] == {"Q2": ["r:Q1:0"]}
    second = graph.complete_result_snapshot({**hop, "k": 2})
    assert second["items"] == ["Q3"]
    assert second["item_facts"] == {"Q3": ["r:Q2:1"]}
    reverse = graph.complete_result_snapshot({"op": "hop", "src_ids": ["Q2"], "rel": "rel:spouse", "reverse": True})
    assert reverse["items"] == ["Q1"] and reverse["item_facts"] == {"Q1": ["r:Q2:0"]}
    assert graph.complete_result_snapshot({**hop, "k": 3})["items"] == []

    def qualifier(year):
        return graph.execute_typed_action("MatchFact", {
            "scope": "qualifier", "key": "point in time", "value": {"type": "year", "value": year},
            "output": "current",
        }, input_handles={"by_arg": {"from_set": {"backend_expr": second}}}, sample_limit=10)

    assert qualifier(2001)["items"] == ["Q3"]
    assert qualifier(1999)["items"] == [], "an earlier edge's qualifier must not leak into the final hop"


def test_kqa_retrieval_tree_uses_snapshot_scope_and_unique_schema_signatures(graph, monkeypatch):
    scope = SchemaScope("entity_set", "S1")
    expected = kqapro_schema_inventory(graph, scope=scope, member_ids=("Q1", "Q2"), member_ids_complete=True)
    expr = graph.retrieval_result_expr(["Q1", "Q2"], {"candidate_digest": "stable-set"})
    actual = schema_inventory_for_backend(graph, scope=scope, member_ids=("Q1",),
                                          member_ids_complete=False, backend_expr=expr)
    assert actual.complete
    assert actual.entries == expected.entries and actual.bindings == expected.bindings
    assert "qual:point in time" not in actual.reachable_entry_ids

    def no_member_scan(member):
        pytest.fail("retrieval schema signatures must be reused across scopes")

    monkeypatch.setattr(graph, "schema_facts_for_member", no_member_scan)
    repeated = schema_inventory_for_backend(graph, scope=scope, backend_expr=expr)
    assert repeated == actual
    assert graph.complete_result_snapshot(expr)["items"] == ["Q1", "Q2"]


def test_retrieval_taxonomy_adds_global_physical_directions_without_changing_legacy_or_topology(graph):
    base = schema_taxonomy_for_backend(graph)
    # Choose an artifact direction gap generically; production uses no list of
    # known bad predicates and observes the entire frozen KB, not the scope.
    entry = next(entry for entry in base.entries
                 if entry.public_id.startswith("rel:") and entry.directions == ("forward",))
    relation = entry.public_id.split(":", 1)[1]
    physical = KQAProGraphFuncs(kb_data={"concepts": {"Q10": {"name": "Thing", "instanceOf": []}}, "entities": {
        "Q1": {"name": "left", "instanceOf": [], "attributes": [], "relations": [
            {"predicate": relation, "object": "Q2", "direction": "forward", "qualifiers": {}},
        ]},
        "Q2": {"name": "right", "instanceOf": [], "attributes": [], "relations": [
            {"predicate": relation, "object": "Q1", "direction": "backward", "qualifiers": {}},
        ]},
    }})
    legacy = schema_taxonomy_for_backend(physical)
    expanded = schema_taxonomy_for_backend(physical, retrieval=True)
    assert legacy.entry(entry.public_id).directions == ("forward",)
    assert expanded.entry(entry.public_id).directions == ("forward", "reverse")
    assert expanded.categories == legacy.categories and expanded.root_ids == legacy.root_ids
    assert tuple(entry.public_id for entry in expanded.entries) == tuple(entry.public_id for entry in legacy.entries)
    assert expanded.source_digest != legacy.source_digest
    assert schema_taxonomy_for_backend(physical) is legacy
    assert schema_taxonomy_for_backend(physical, retrieval=True) is expanded

    scope = SchemaScope("entity_set", "S1")
    root = physical.retrieval_result_expr(["Q1"], {})
    fast = schema_inventory_for_backend(physical, scope=scope, backend_expr=root)
    ordinary = schema_inventory_for_backend(physical, scope=scope, member_ids=["Q1"],
                                           member_ids_complete=True, retrieval=True)
    assert fast.entries == ordinary.entries and fast.bindings == ordinary.bindings
    assert any(binding.entry_id == entry.public_id and binding.direction == "reverse"
               and binding.availability == "empty" for binding in ordinary.bindings)
    old_inventory = schema_inventory_for_backend(physical, scope=scope, member_ids=["Q1"],
                                                member_ids_complete=True)
    assert not any(binding.entry_id == entry.public_id and binding.direction == "reverse"
                   for binding in old_inventory.bindings)


def test_retrieval_context_keeps_extension_call_contract():
    calls = []
    taxonomy = SimpleNamespace(schema_taxonomy=lambda: calls.append("taxonomy") or None)
    with pytest.raises(TypeError, match="schema_backend_taxonomy_invalid"):
        schema_taxonomy_for_backend(taxonomy, retrieval=True)
    assert calls == ["taxonomy"]

    def inventory(**kwargs):
        calls.append(kwargs)
        return None

    extension = SimpleNamespace(schema_inventory=inventory)
    with pytest.raises(TypeError, match="schema_backend_inventory_invalid"):
        schema_inventory_for_backend(extension, scope=SchemaScope("entity_set", "S1"), retrieval=True)
    assert "retrieval" not in calls[-1]


def test_small_freebase_scope_uses_complete_immutable_ids():
    graph = FBGraphFuncs.__new__(FBGraphFuncs)
    expr = graph.retrieval_result_expr(["m.b", "m.a"], {})
    assert expr == {"op": "ids", "ids": ["m.a", "m.b"]}
    assert copy.deepcopy(expr) is expr
    assert "fb:m.a" in graph._backend_expr_where(expr)


@pytest.mark.parametrize("member_count", [1000, 1001, 4482])
def test_freebase_inline_scope_is_bounded_by_members_as_well_as_query_bytes(member_count):
    from tot.agent.fb_graph_funcs import MAX_RETRIEVAL_INLINE_MEMBERS, NS

    graph = FBGraphFuncs.__new__(FBGraphFuncs)
    # Even a generous byte budget must not make a many-member VALUES join
    # exceed Virtuoso's optimizer limits. The store receives every member.
    graph._retrieval_inline_bytes = 1024 * 1024
    members = [f"m.{index}" for index in reversed(range(member_count))]
    registered = []
    reference = {"op": "retrieval_ref", "ref": "a" * 64, "size": member_count}

    def register(values):
        registered.append(tuple(values))
        return reference

    graph._retrieval_membership = lambda: SimpleNamespace(register=register)
    result = graph.retrieval_result_expr(members, {})
    if member_count <= MAX_RETRIEVAL_INLINE_MEMBERS:
        assert result == {"op": "ids", "ids": sorted(members)}
        assert registered == []
    else:
        assert result == reference
        assert registered == [tuple(NS + member for member in sorted(members))]


@pytest.mark.parametrize("members,error", [
    (["m.a", "ns:m.a"], "noncanonical"),
    (["m.a", "http://rdf.freebase.com/ns/m.a"], "noncanonical"),
    (["m.a", "m.a"], "duplicate"),
])
def test_freebase_scope_rejects_source_identity_collisions(members, error):
    with pytest.raises(ValueError, match=error):
        FBGraphFuncs.__new__(FBGraphFuncs).retrieval_result_expr(members, {})


def test_expression_fingerprints_distinguish_refs_and_snapshot_witnesses():
    first = {"op": "retrieval_ref", "ref": "a" * 64, "size": 2}
    second = {**first, "ref": "b" * 64}
    assert _backend_expr_fingerprint(first) != _backend_expr_fingerprint(second)
    snapshot = {"op": "snapshot", "kind": "entity_set", "items": ["Q1"], "item_facts": {"Q1": ["r:Q1:0"]}}
    changed = {**snapshot, "item_facts": {"Q1": ["r:Q1:1"]}}
    assert _backend_expr_fingerprint(snapshot) != _backend_expr_fingerprint(changed)


def test_teacher_retrieve_stage_checks_full_scope_without_clipping_it(graph):
    expr = graph.retrieval_result_expr(["Q1", "Q2"], {})
    step = {"uid": "R1", "kind": "retrieve", "produces": "S1", "retrieve": {"anchor_id": "Q2"}}
    meta = {"by_step": "R1", "members": ["Q1"], "members_limited": True,
            "exact_size": 2, "backend_expr": expr, "retrieval_receipt": {"complete": True},
            "actual": {"kind": "retrieve", "query": "Shared"}}
    agent = SimpleNamespace(gfunc=graph)
    okay, reason, proof = attest_meta(step, meta, {"S1": meta}, agent)
    assert okay, reason
    assert meta["members"] == ["Q1"] and meta["exact_size"] == 2
    assert graph.count_backend_expr(meta["backend_expr"])["value"] == 2
    detector = StageDetectorSteps([step], log_fn=lambda *args: None)
    detector.agent = agent
    state = {"sets_meta": {"S1": meta}, "retrieved_anchors": {}}
    assert detector._is_step_done(step, state)
    assert meta["members"] == ["Q1"] and meta["exact_size"] == 2
    assert state["retrieved_anchors"] == {}
    absent = {**step, "retrieve": {"anchor_id": "Q404"}}
    assert attest_meta(absent, copy.deepcopy(meta), {"S1": meta}, agent)[1] == "anchor_mismatch"
