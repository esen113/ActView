import copy
import pytest

from tot.agent.GraphAgent import GraphAgent
from tot.protocol.answers import (
    answer_atoms,
    answer_contract,
    project_temporal_answer,
)
from tot.protocol.evidence import EvidenceFrontier, EvidenceFrontierBuilder


def _frontier(*values):
    source = {"kind": "observation", "observation_id": "O7"}
    return EvidenceFrontier(
        sets={"S0": source},
        values={
            "set:S0": {
                "name": {str(value): source for value in values},
            }
        },
    )


def test_answer_atoms_preserve_scalar_commas():
    assert answer_atoms("Washington, D.C.") == ("Washington, D.C.",)


def test_temporal_answer_projection_preserves_precision_and_normalizes_midnight():
    assert project_temporal_answer("2008-11-04-08:00") == "2008-11-04"
    assert project_temporal_answer("1945-04-12T00:00:00Z") == "1945-04-12"
    assert (
        project_temporal_answer("1945-04-12T12:30:00Z")
        == "1945-04-12t12:30:00z"
    )
    assert project_temporal_answer("1945", "xsd:gYear") == "1945"


def test_finish_authorizes_low_precision_date_using_public_property_type() -> None:
    frontier = EvidenceFrontierBuilder.from_observation_records(
        entries=[
            {
                "observation_id": "O1",
                "visible_set_ids": ["S0"],
                "shown_sets": {
                    "S0": {
                        "display_id": "S0",
                        "feat_keys": ["people.person.date_of_birth"],
                        "feat_values": {
                            "people.person.date_of_birth": ["1656-08:00"],
                        },
                        "property_types": {
                            "people.person.date_of_birth": "type.datetime",
                        },
                    }
                },
            }
        ],
        sets_meta={"S0": {}},
    )

    assert answer_contract.authorize("1656", frontier).allowed is True


def test_visible_name_with_comma_is_one_answer():
    decision = answer_contract.authorize(
        "Washington, D.C.",
        _frontier("Washington, D.C."),
    )

    assert decision.allowed is True
    assert decision.atoms == ("Washington, D.C.",)
    assert decision.representation == "structured"


@pytest.mark.parametrize("name", ['A song "Finale"', '"Opening', 'Closing`'])
def test_finish_preserves_public_name_edge_punctuation(name):
    decision = answer_contract.authorize([name], _frontier(name))
    assert decision.allowed
    assert decision.atoms == (name,)
    assert not answer_contract.authorize([name], _frontier(name.strip('`"'))).allowed


@pytest.mark.parametrize("answer", ['"Alice"', '`Alice`'])
def test_paired_answer_presentation_remains_supported(answer):
    assert answer_contract.authorize(answer, _frontier('Alice')).allowed
    assert answer_contract.authorize(answer, _frontier(answer)).allowed


@pytest.mark.parametrize("answer", ['"S0"', '`S0`', '" S0 "', '"__auto_set_1"'])
def test_quoted_internal_handles_do_not_become_public_answers(answer):
    assert not answer_contract.authorize(answer, _frontier(answer)).allowed


def test_finish_legacy_split_keeps_real_trailing_quote():
    names = ['A song "Finale"', 'Another song']
    decision = answer_contract.authorize_legacy('; '.join(names), _frontier(*names))
    assert decision.allowed
    assert decision.atoms == tuple(names)


def test_legacy_comma_join_requires_explicit_migration_api():
    strict = answer_contract.authorize("Alice, Bob", _frontier("Alice", "Bob"))
    decision = answer_contract.authorize_legacy(
        "Alice, Bob", _frontier("Alice", "Bob")
    )

    assert strict.allowed is False
    assert strict.reason == "finish_answer_not_visible"
    assert decision.allowed is True
    assert decision.atoms == ("Alice", "Bob")
    assert decision.representation == "legacy_delimited"


def test_unseen_answer_and_internal_set_are_rejected():
    unseen = answer_contract.authorize("Carol", _frontier("Alice"))
    internal = answer_contract.authorize("S0", _frontier("S0"))

    assert unseen.allowed is False
    assert unseen.reason == "finish_answer_not_visible"
    assert internal.allowed is False
    assert internal.reason == "finish_internal_set_handle"


def test_raw_entity_requires_value_evidence_not_only_preview_membership():
    source = {"kind": "observation", "observation_id": "O3"}
    preview_only = EvidenceFrontier(entities={"m.abc": source})
    named = EvidenceFrontier(
        entities={"m.abc": source},
        values={"set:S0": {"name": {"m.abc": source}}},
    )

    assert answer_contract.authorize("m.abc", preview_only).reason == "finish_raw_identifier"
    assert answer_contract.authorize("m.abc", named).allowed is True


def test_visible_unlabeled_node_identifier_is_a_public_answer_fallback():
    source = {
        "kind": "observation",
        "observation_id": "O4",
        "surface": "node",
        "has_public_label": False,
    }
    frontier = EvidenceFrontier(
        entities={"g.123": source},
        unlabeled_entities=("g.123",),
    )

    decision = answer_contract.authorize("g.123", frontier)

    assert decision.allowed is True
    assert decision.sources[0]["equivalence"] == "visible_unlabeled_entity"


def test_visible_identifier_with_public_label_still_requires_the_label_value():
    source = {
        "kind": "observation",
        "observation_id": "O4",
        "surface": "node",
        "has_public_label": True,
    }
    frontier = EvidenceFrontier(entities={"m.abc": source})

    assert answer_contract.authorize("m.abc", frontier).reason == "finish_raw_identifier"


def test_count_result_authorizes_zero_and_boolean_derivation():
    frontier = EvidenceFrontierBuilder.from_observation_records(
        entries=[
            {
                "observation_id": "O4",
                "visible_set_ids": ["S0"],
                "typed_results": [
                    {"display_id": "S0", "kind": "count", "value": 0}
                ],
            }
        ],
        sets_meta={"S0": {}},
    )

    assert answer_contract.authorize("0", frontier).allowed is True
    no = answer_contract.authorize("no", frontier)
    assert no.allowed is True
    assert no.sources[0]["equivalence"] == "boolean_from_count"


def test_typed_boolean_result_authorizes_yes_no_rendering():
    frontier = EvidenceFrontierBuilder.from_observation_records(
        entries=[
            {
                "observation_id": "O5",
                "visible_set_ids": ["S1"],
                "typed_results": [
                    {"display_id": "S1", "kind": "boolean", "value": True}
                ],
            }
        ],
        sets_meta={"S1": {}},
    )

    yes = answer_contract.authorize("yes", frontier)
    assert yes.allowed is True
    assert yes.sources[0]["equivalence"] == "boolean_public_rendering"


def test_typed_quantity_is_authorized_as_one_rendered_value():
    frontier = EvidenceFrontierBuilder.from_observation_records(
        entries=[
            {
                "observation_id": "O9",
                "visible_set_ids": ["S1"],
                "typed_results": [
                    {
                        "display_id": "S1",
                        "kind": "scalar",
                        "value": {"type": "quantity", "value": "42", "unit": "kg"},
                    }
                ],
            }
        ],
        sets_meta={"S1": {}},
    )

    decision = answer_contract.authorize("42 kg", frontier)
    assert decision.allowed is True
    assert decision.sources[0]["equivalence"] == "typed_quantity_rendering"


def test_structured_multi_answer_remains_structured():
    decision = answer_contract.authorize(["Alice", "Bob"], _frontier("Alice", "Bob"))

    assert decision.allowed is True
    assert decision.atoms == ("Alice", "Bob")
    assert decision.representation == "structured"


def test_answer_encoder_preserves_scalar_and_structures_multiple_values():
    assert answer_contract.encode(["Washington, D.C."]) == "Washington, D.C."
    assert answer_contract.encode(["Alice", "Bob", "Alice"]) == ["Alice", "Bob"]
    assert answer_contract.encode([]) == []
    assert answer_contract.encode(None) == ""
    assert answer_contract.encode([None]) == ""
    assert answer_contract.encode("") == ""


def _empty_projection_frontier():
    return EvidenceFrontierBuilder.from_observation_records(entries=[{
        "observation_id": "O9", "visible_set_ids": ["S0"],
        "shown_sets": {"S0": {
            "display_id": "S0", "feat_keys": ["name"],
            "feature_reads": {"name": {
                "requested_field": "name", "status": "complete",
                "complete": True, "values": [],
            }},
        }},
    }], sets_meta={"S0": {}})


def test_explicit_empty_answer_uses_complete_public_read_and_a_requirement():
    from tot.protocol.authorization import authorize

    frontier = _empty_projection_frontier()
    decision = answer_contract.authorize([], frontier)
    assert decision.allowed and decision.representation == "empty_projection"
    requirement, = decision.requirements()
    assert requirement["value"] == [] and requirement["resolved"]
    assert requirement["source"]["observation_id"] == "O9"
    assert requirement["source"]["scope"] == "set:S0"
    result = authorize({"name": "Finish", "args": {"final answer": []}}, frontier)
    assert result.allowed
    assert result.requirements == decision.requirements()


@pytest.mark.parametrize("kind", ["value_set", "predicate_set"])
def test_complete_empty_typed_projection_uses_the_same_public_read_contract(kind):
    from tot.protocol.results import render_typed_observation, typed_result_observation_record
    from tot.protocol.evidence import attest_evidence_frontier, load_evidence_attestation

    result = {"kind": kind, "status": "empty", "items": [], "exact_size": 0,
              "size_exact": True, "limited": False}
    text = "\n".join(render_typed_observation(display_id="S2", action_name="Project",
                                           action_args={"from_set": "S1", "field": "value"}, result=result))
    assert "Answer-value read:" in text and '"complete": true' in text
    record = typed_result_observation_record(display_id="S2", result=result)
    frontier = EvidenceFrontierBuilder.from_observation_records(entries=[{
        "observation_id": "O2", "typed_results": [record], "text": text,
    }])
    assert answer_contract.authorize([], frontier).allowed
    restored = load_evidence_attestation(attest_evidence_frontier(frontier))
    assert restored.digest == frontier.digest
    assert answer_contract.authorize([], restored).allowed


@pytest.mark.parametrize("patch", [
    {"kind": "entity_set"}, {"kind": "fact_set"}, {"status": "failed"},
    {"limited": True}, {"size_exact": False}, {"exact_size": 2}, {"exact_size": "0"},
    {"items": ["value"]}, {"value": None}, {"size_exact": None},
])
def test_typed_empty_preview_or_incomplete_result_does_not_authorize_empty_finish(patch):
    from tot.protocol.results import typed_result_observation_record, render_typed_observation

    result = {"kind": "value_set", "status": "empty", "items": [], "exact_size": 0,
              "size_exact": True, "limited": False, **patch}
    record = typed_result_observation_record(display_id="S2", result=result)
    assert "feature_reads" not in record
    assert "Answer-value read:" not in "\n".join(render_typed_observation(
        display_id="S2", action_name="Project", action_args={}, result=result))
    frontier = EvidenceFrontierBuilder.from_observation_records(entries=[{"typed_results": [record]}])
    assert not answer_contract.authorize([], frontier).allowed


def test_normalization_cannot_upgrade_missing_backend_completeness_to_an_empty_read():
    from tot.protocol.results import normalize_typed_result, typed_result_observation_record

    raw = {"kind": "value_set", "items": []}
    normalized = normalize_typed_result(raw)
    # Normal set-size display defaults are not a backend completeness receipt.
    assert normalized["answer_read_complete"] is False
    assert "feature_reads" not in typed_result_observation_record(display_id="S2", result=normalized)


@pytest.mark.parametrize("answer", [None, "", "[]", {}, [None], [""], [[]]])
def test_empty_looking_values_are_not_an_explicit_empty_answer(answer):
    assert answer_contract.authorize(answer, _empty_projection_frontier()).reason == "finish_empty_answer"


@pytest.mark.parametrize("defect", ["no_read", "hidden_scope", "partial", "failed", "nonempty", "malformed"])
def test_empty_answer_requires_visible_complete_read_not_a_preview_or_metadata(defect):
    frontier = copy.deepcopy(_empty_projection_frontier())
    read = frontier.feature_reads["set:S0"]["name"]
    if defect == "no_read":
        frontier.feature_reads = {}
    elif defect == "hidden_scope":
        frontier.sets = {}
    elif defect in {"partial", "failed"}:
        read.update(status="incomplete" if defect == "partial" else "failed", complete=False)
    elif defect == "nonempty":
        read["values"] = [{"value": "Alice", "datatype": "type.text"}]
    else:
        read["values"] = None
    assert answer_contract.authorize([], frontier).reason == "finish_empty_answer"


@pytest.mark.parametrize("complete", [True, False])
def test_empty_finish_authority_survives_source_less_attestation(complete):
    from tot.protocol.evidence import attest_evidence_frontier, load_evidence_attestation

    frontier = _empty_projection_frontier()
    read = frontier.feature_reads["set:S0"]["name"]
    read.update(complete=complete, status="complete" if complete else "incomplete")
    restored = load_evidence_attestation(attest_evidence_frontier(frontier))
    assert restored.digest == frontier.digest
    assert "source" not in restored.feature_reads["set:S0"]["name"]
    runtime = answer_contract.authorize([], frontier)
    audited = answer_contract.authorize([], restored)
    assert runtime.allowed == audited.allowed == complete
    assert runtime.reason == audited.reason
    if complete:
        assert audited.requirements()[0]["source"]["scope"] == "set:S0"
        assert "observation_id" not in audited.requirements()[0]["source"]


@pytest.mark.parametrize("answer", [[], "", "Unobserved answer", "m.not_public", "S9"])
def test_runtime_submission_does_not_certify_an_unsupported_training_answer(answer):
    from tot.protocol.authorization import authorize
    frontier = EvidenceFrontier()
    action = {"name": "Finish", "args": {"final answer": answer}}
    strict = authorize(action, frontier)
    submission = authorize(action, frontier, require_answer_evidence=False)
    assert not strict.allowed
    assert submission.allowed and submission.canonical_action == action
    assert submission.to_dict()["requirements_complete"] is False
    assert submission.unresolved


def test_supported_answer_has_same_certificate_in_runtime_and_offline_audit():
    from tot.protocol.authorization import authorize
    action = {"name": "Finish", "args": {"final answer": []}}
    frontier = _empty_projection_frontier()
    assert authorize(action, frontier) == authorize(action, frontier, require_answer_evidence=False)


def test_typed_handle_rendering_has_one_public_owner():
    handle = {
        "typed_items": [
            {"type": "quantity", "value": "42", "unit": "kg"},
            "rel:place of birth",
            True,
            "wd:Q1",
            "wd:Q1",
        ]
    }

    assert answer_contract.values_from_handle(
        handle,
        label_resolver=lambda value: "Alice" if value == "wd:Q1" else "",
    ) == ["42 kg", "place of birth", "yes", "Alice"]


def test_trace_finish_probe_uses_structured_answer_contract():
    agent = GraphAgent.__new__(GraphAgent)
    agent.answer = ["Washington, D.C.", "New York"]
    agent.key = ["unused"]

    probe = agent._trace_finish_probe(True)

    assert probe["final_answer"] == ["Washington, D.C.", "New York"]
    assert probe["answer_candidates"] == ["Washington, D.C.", "New York"]


def test_temporal_answer_projects_gyear_timezone_without_losing_precision() -> None:
    from tot.protocol.answers import project_temporal_answer

    assert project_temporal_answer("1991-08:00", "xsd:gYear") == "1991"
    assert (
        project_temporal_answer("2008-11-04-08:00", "xsd:date")
        == "2008-11-04"
    )


def test_temporal_values_from_frontier_uses_public_observation_lexical() -> None:
    frontier = EvidenceFrontier(
        sets={"S4": {}},
        values={
            "set:S4": {
                "tv.regular_tv_appearance.from": {
                    "1991-08:00": {
                        "kind": "observation",
                        "observation_id": "O8",
                    }
                }
            }
        },
    )

    assert answer_contract.temporal_values_from_frontier(
        frontier,
        set_id="S4",
        field_name="tv.regular_tv_appearance.from",
    ) == ["1991-08:00"]
