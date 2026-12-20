"""Resource disclosure does not broaden literal equality or expose gold IDs."""
from dataclasses import replace

from tot.protocol.authorization import authorize
from tot.protocol.grounding import GroundingPlanner
from tot.protocol.intents import FilterIntent, IdentityReference, value_source_from_dict
from tests.test_schema_evidence_v2 import evidence, surface
from tot.agent.kqapro_graph_funcs import KQAProGraphFuncs
from tot.protocol.evidence import EvidenceFrontier


def resource_action(value="m.college"):
    return {"name": "Filter", "args": {"from_set": "S0", "attr": "test.kind",
            "op": "==", "value": value, "value_type": "entity_reference"}}


def resource_frontier(*, disclosed=True):
    field = surface(field="test.kind", capabilities=("hop", "filter"), value_types=())
    identity = surface("catalog", "identities", field="m.college",
                       capabilities=("identity_select",), value_types=("entity_reference",), entries=disclosed)
    return evidence(field, identity, question="What college did the actor attend?")


def test_disclosed_identity_does_not_need_its_label_verbatim_in_question():
    wire = resource_action()
    frontier = resource_frontier()
    assert authorize(wire, frontier).allowed
    intent = FilterIntent.from_action(wire, value_source=IdentityReference("m.college"))
    plan = GroundingPlanner().plan(wire, frontier, semantic_intent=intent)
    assert plan.ready and plan.next_action == wire
    assert value_source_from_dict(intent.value_source.to_dict()) == intent.value_source


def test_teacher_identity_annotation_is_not_public_evidence():
    wire = resource_action()
    frontier = resource_frontier(disclosed=False)
    assert not authorize(wire, frontier).allowed
    intent = FilterIntent.from_action(wire, value_source=IdentityReference("m.college"))
    plan = GroundingPlanner().plan(wire, frontier, semantic_intent=intent)
    assert not plan.ready and plan.next_action is None


def test_visible_entity_id_is_usable_without_fake_catalog_membership():
    frontier = resource_frontier(disclosed=False)
    frontier.entities["m.college"] = {"kind": "observation", "observation_id": "O1"}
    assert authorize(resource_action(), frontier).allowed
    assert not authorize(resource_action("College"), frontier).allowed


def test_navigation_does_not_reopen_catalog_for_an_already_public_identity():
    from tot.agent.GraphAgent import GraphAgent

    frontier = resource_frontier(disclosed=False)
    frontier.entities["m.college"] = {"kind": "observation", "observation_id": "O1"}
    agent = GraphAgent.__new__(GraphAgent)
    agent.evidence_frontier = lambda **kwargs: frontier
    def unexpected_catalog(*args, **kwargs):
        raise AssertionError("An already public identity needs no second catalog lookup")
    agent._schema_context = unexpected_catalog
    assert agent.build_catalog_navigation_probe(resource_action(), st={})["all_ready"]


def test_identity_does_not_authorize_resource_comparison_on_text_field():
    frontier = resource_frontier()
    text_field = surface(field="test.kind", value_types=("string",))
    frontier.schema_frontiers["entity_set:S0"] = text_field.to_runtime_dict()
    assert authorize(resource_action(), frontier).reason == "datatype_operator_incompatible"
    assert not authorize({"name": "Compare", "args": {"from_set": "S0", "value": "Munoz",
                          "value_type": "string", "op": "=="}}, frontier).allowed


def test_ambiguous_public_name_never_picks_first_candidate():
    frontier = resource_frontier()
    raw = frontier.schema_frontiers["catalog:identities"]
    first = raw["entries"][0]
    first["label"] = "College"
    second = {**first, "public_id": "m.another"}
    raw["entries"] = [first, second]
    raw["bindings"].append({**raw["bindings"][0], "entry_id": "m.another"})
    assert not authorize(resource_action("College"), frontier).allowed
    assert authorize(resource_action("m.college"), frontier).allowed


def test_native_alias_candidates_support_name_lookup_not_string_compare():
    kb = {"concepts": {"C": {"name": "place", "instanceOf": []}}, "entities": {"Q1": {"name": "New York City", "aliases": ["NYC"],
            "instanceOf": [], "attributes": [], "relations": []}}}
    g = KQAProGraphFuncs(kb_data=kb)
    receipt = g.public_identity_candidates("Where is NYC?", limit=20)
    candidate, = receipt["candidates"]
    frontier = EvidenceFrontier(question="Where is NYC?", entities={"Q1": {
        "kind": "observation", "surface": "public_identity_candidates", "identity": candidate}})
    assert candidate["name_lookup_complete"] is True
    assert authorize({"name": "Project", "args": {"source": "named_entities", "name": "New York City"}}, frontier).allowed
    assert frontier.resolve({"kind": "value", "value": "New York City", "datatype": "string",
                             "allowed_sources": ["question", "observation"]}) is None
    assert g.public_identity_candidates("Where is New Yrok City?", limit=20)["candidates"] == []


def test_alias_match_does_not_hide_other_canonical_name_lookup_members():
    kb = {"concepts": {"C": {"name": "place", "instanceOf": []}}, "entities": {
        "Q1": {"name": "City", "aliases": ["NYC"], "instanceOf": [], "attributes": [], "relations": []},
        "Q2": {"name": "City", "instanceOf": [], "attributes": [], "relations": []},
    }}
    g = KQAProGraphFuncs(kb_data=kb)
    candidate, = g.public_identity_candidates("Where is NYC?", limit=20)["candidates"]
    assert candidate["public_id"] == "Q1" and candidate["name_lookup_complete"] is False
    frontier = EvidenceFrontier(question="Where is NYC?", entities={"Q1": {"kind": "observation", "identity": candidate}})
    assert not authorize({"name": "Project", "args": {"source": "named_entities", "name": "City"}}, frontier).allowed


def test_candidate_page_shares_opportunities_without_claiming_complete_name_lookup():
    from tot.protocol.identity import select_identity_candidate_page

    assert select_identity_candidate_page({"long popular": ["a", "b", "c"], "short": ["d"]}, limit=2) == ("a", "d")
    assert select_identity_candidate_page({"one": ["a", "b"], "two": ["a", "c"]}, limit=3) == ("a", "b", "c")
    kb = {"concepts": {"C": {"name": "place", "instanceOf": []}}, "entities": {f"Q{i}": {"name": "City", "instanceOf": [], "attributes": [], "relations": []} for i in range(3)}}
    g = KQAProGraphFuncs(kb_data=kb)
    receipt = g.public_identity_candidates("City", limit=2)
    assert len(receipt["candidates"]) == 2 and receipt["has_more"]
    assert not any(row["name_lookup_complete"] for row in receipt["candidates"])
    page = g.public_identity_candidate_page(["City"], limit=2, after_id=receipt["groups"][0]["next_after"])
    assert [row["public_id"] for row in page["candidates"]] == ["Q2"]
    assert not page["has_more"] and not page["candidates"][0]["name_lookup_complete"]


def test_query_batches_cover_every_escaped_term_and_use_utf8_bytes():
    from tot.protocol.identity import identity_query_batches, identity_name_variants
    import pytest

    terms = ['"你好"', '"Governor"', '"governor"', '"a"']
    batches = identity_query_batches(terms, max_bytes=16)
    assert sorted(term for batch in batches for term in batch) == sorted(terms)
    assert all(len(" ".join(batch).encode("utf-8")) <= 16 for batch in batches)
    assert "State bird" in identity_name_variants("state bird")
    assert "iPhone model" in identity_name_variants("iPhone model")
    with pytest.raises(ValueError, match="term_budget"):
        identity_query_batches(['"你好"'], max_bytes=4)
