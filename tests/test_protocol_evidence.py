from __future__ import annotations

from decimal import Decimal

import pytest

from tot.protocol.evidence import (
    EvidenceFrontier,
    EvidenceFrontierBuilder,
    ObservationRecord,
    attest_evidence_frontier,
    grounding_values_match,
    load_evidence_attestation,
    typed_result_observation_record,
)
from tot.protocol.literals import canonical_quantity, canonical_url


@pytest.mark.parametrize("datatype", ["", "type.datetime"])
@pytest.mark.parametrize("question,value", [
    ("in 1992", "1992-01-01"),
    ("in 1992", "1992-12-31"),
    ("in 01-1992", "1992-01-01"),
    ("in 10-1992", "1992-10-31"),
])
def test_question_aliases_cannot_restore_hidden_calendar_precision(datatype, question, value):
    frontier = EvidenceFrontier(question=question, question_temporal_values=(value,))
    assert frontier.resolve({"kind": "value", "value": value, "datatype": datatype,
                             "allowed_sources": ["question"]}) is None


@pytest.mark.parametrize("datatype", ["", "type.datetime"])
def test_explicit_interval_requirement_can_use_question_boundaries(datatype):
    frontier = EvidenceFrontier(question="in 10-1992")
    requirement = {"kind": "value", "value": "1992-10-01", "datatype": datatype,
                   "allowed_sources": ["question"], "rule": "question_interval_start"}
    assert frontier.resolve(requirement) is not None
    assert frontier.resolve({**requirement, "value": "1992-10-31"}) is None


def test_calendar_shaped_text_identifiers_keep_lexical_evidence():
    frontier = EvidenceFrontier(question="The identifier is 10-1992.")
    requirement = {"kind": "value", "value": "1992-10", "datatype": "type.text",
                   "allowed_sources": ["question"]}
    assert frontier.resolve(requirement) is None
    assert frontier.resolve({**requirement, "value": "10-1992"}) is not None


def test_shared_literal_contract_covers_public_kqa_unit_and_url_equivalence():
    assert canonical_quantity({"value": 98, "unit": "minutes"})[:2] == (
        "duration_s",
        Decimal("5880"),
    )
    assert canonical_quantity({"value": 2, "unit": "feet"})[:2] == (
        "length_m",
        Decimal("0.6096"),
    )
    assert canonical_url("https://www.Example.com/") == "http://example.com"
    assert grounding_values_match(
        "https://www.example.com/",
        "http://example.com",
        "url",
    )
    assert not grounding_values_match("0166", "166", "string")


def test_observation_record_keeps_text_and_authority_in_one_schema():
    record = ObservationRecord(
        step_idx=4,
        observation_id="O4",
        action_json='{"name":"NodeFeature","args":{}}',
        text="Visible value: 2012",
        shown_nodes={
            "m.event": {
                "feat_keys": ["event.start"],
                "feat_values": {"event.start": ["2012"]},
            }
        },
        visible_set_ids=["S0"],
    ).to_dict()

    assert record["raw"] == record["text"] == "Visible value: 2012"
    assert record["shown_sets"] == {}
    assert record["typed_results"] == []
    assert record["compressed"] is False
    assert record["visible_set_ids"] == ["S0"]


def _entry(*, compressed=False, relation="rel:visible", value="2012"):
    return {
        "step_idx": 3,
        "compressed": compressed,
        "visible_set_ids": ["__auto_set_0"],
        "shown_sets": {
            "__auto_set_0": {
                "display_id": "S0",
                "visible_member_ids": ["m.event"],
                "visible_rels": [relation],
                "visible_category_ids": ["cat_01"],
                "feat_keys": ["event.start"],
                "feat_values": {"event.start": [value]},
            }
        },
        "shown_nodes": {
            "m.event": {
                "rels": [relation],
                "feat_keys": ["event.start"],
                "feat_values": {"event.start": [value]},
            }
        },
    }


def _frontier(entries):
    return EvidenceFrontierBuilder.from_observation_records(
        entries=entries,
        sets_meta={"__auto_set_0": {"members": ["m.event"]}},
        internal_to_display={"__auto_set_0": "S0"},
        visible_set_ids=["S0"],
        question="Which event started in 2012?",
        question_temporal_values=["2012"],
    )


def test_builder_projects_one_public_namespace_and_all_reference_families():
    frontier = _frontier([_entry()])

    assert frontier.set_handles == ("S0",)
    assert "__auto_set_0" not in frontier.sets
    assert frontier.surfaces_by_set["S0"]["relations"] == ("rel:visible",)
    assert frontier.surfaces_by_set["S0"]["category_ids"] == ("cat_01",)
    assert frontier.surfaces_by_set["S0"]["feature_keys"] == ("event.start",)
    assert "event.start" in frontier.fields["set:S0"]
    assert "2012" in frontier.values["set:S0"]["event.start"]
    assert frontier.visible_values["m.event"]["event.start"] == ("2012",)


def test_visible_relation_surface_is_field_authority_for_the_same_set():
    frontier = _frontier([_entry(relation="pred:instance_of")])

    source = frontier.resolve(
        {
            "kind": "field",
            "value": "pred:instance_of",
            "scopes": [{"kind": "set", "id": "S0"}],
            "allowed_sources": ["observation"],
        }
    )

    assert source is not None
    assert source["kind"] == "observation"
    assert "pred:instance_of" in frontier.fields["set:S0"]


def test_builder_excludes_compressed_observation_authority():
    frontier = _frontier(
        [
            _entry(),
            _entry(compressed=True, relation="rel:hidden", value="1999"),
        ]
    )

    assert "rel:hidden" not in frontier.surfaces_by_set["S0"]["relations"]
    assert "1999" not in frontier.values["set:S0"]["event.start"]


def test_builder_scopes_only_already_visible_member_evidence_to_set():
    frontier = EvidenceFrontierBuilder.from_observation_records(
        entries=[
            {
                "step_idx": 1,
                "visible_set_ids": ["S0"],
                "shown_nodes": {
                    "m.member": {
                        "rels": ["rel:member"],
                        "feat_keys": ["name"],
                        "feat_values": {"name": ["Visible Name"]},
                    }
                },
                "shown_sets": {
                    "S0": {
                        "display_id": "S0",
                        "visible_member_ids": ["m.member"],
                    }
                },
            }
        ],
        sets_meta={"S0": {"members": ["m.member", "m.hidden"]}},
        visible_set_ids=["S0"],
    )

    assert frontier.surfaces_by_set["S0"]["relations"] == ("rel:member",)
    assert "Visible Name" in frontier.values["set:S0"]["name"]
    assert "m.hidden" not in frontier.entities


def test_hidden_state_membership_cannot_scope_node_evidence_to_set():
    frontier = EvidenceFrontierBuilder.from_observation_records(
        entries=[
            {
                "visible_set_ids": ["S0"],
                "shown_nodes": {
                    "m.member": {
                        "rels": ["rel:visible_elsewhere"],
                        "feat_keys": ["secret.field"],
                    }
                },
            }
        ],
        sets_meta={"S0": {"members": ["m.member"]}},
        visible_set_ids=["S0"],
    )

    assert frontier.surfaces_by_node["m.member"]["relations"] == (
        "rel:visible_elsewhere",
    )
    assert frontier.surfaces_by_set["S0"]["relations"] == ()
    assert "secret.field" not in frontier.fields.get("set:S0", {})


def test_frontier_digest_tracks_authority_not_observation_id_or_question_prose():
    first = _frontier([_entry()])
    changed_source = _entry()
    changed_source["step_idx"] = 99
    second = EvidenceFrontierBuilder.from_observation_records(
        entries=[changed_source],
        sets_meta={"__auto_set_0": {"members": ["m.event"]}},
        internal_to_display={"__auto_set_0": "S0"},
        visible_set_ids=["S0"],
        question="Different wording with the same public authority",
    )
    changed_authority = _frontier([_entry(relation="rel:different")])

    assert first.digest == second.digest
    assert first.digest != changed_authority.digest


def test_builder_fails_closed_on_unmapped_internal_handle_in_strict_mode():
    with pytest.raises(RuntimeError, match="evidence_set_display_mapping_missing"):
        EvidenceFrontierBuilder.from_observation_records(
            entries=[],
            sets_meta={"__auto_set_0": {}},
            include_all_set_handles=True,
            strict_namespace=True,
        )


def test_legacy_attestation_adapter_uses_only_attested_public_evidence():
    frontier = EvidenceFrontier.from_dict(
        {
            "set_handles": ["S0"],
            "surfaces_by_set": {
                "S0": {
                    "relations": ["rel:visible"],
                    "category_ids": ["cat_01"],
                    "feature_keys": ["event.start"],
                }
            },
            "surfaces_by_node": {
                "m.event": {
                    "relations": ["rel:visible"],
                    "feature_keys": ["event.start"],
                }
            },
            "visible_values": {"m.event": {"event.start": ["2012"]}},
        },
        question="Which event started in 2012?",
    )

    assert frontier.set_handles == ("S0",)
    assert "__auto_set_0" not in frontier.to_dict()
    assert "event.start" in frontier.fields["set:S0"]
    assert "event.start" in frontier.fields["entity:m.event"]
    assert "2012" in frontier.values["entity:m.event"]["event.start"]
    assert frontier.resolve(
        {
            "kind": "field",
            "value": "event.start",
            "scopes": [{"kind": "set", "id": "S0"}],
        }
    )


def test_frontier_carries_only_explicit_class_bucket_and_unit_evidence():
    frontier = EvidenceFrontierBuilder.from_observation_records(
        entries=[],
        visible_set_ids=["S0"],
        visible_classes={"people.person": {"kind": "observation"}},
        visible_buckets_by_set={
            "S0": {"tb_01": {"kind": "observation"}}
        },
        visible_units={"kilogram": {"kind": "observation"}},
    )

    assert frontier.resolve({"kind": "class", "value": "people.person"})
    assert frontier.resolve(
        {
            "kind": "bucket",
            "value": "tb_01",
            "scopes": [{"kind": "set", "id": "S0"}],
        }
    )
    assert frontier.resolve(
        {
            "kind": "unit",
            "value": "kilogram",
            "allowed_sources": ["observation"],
        }
    )
    assert frontier.resolve({"kind": "class", "value": "hidden.type"}) is None


def test_fixed_public_prompt_values_remain_visible_after_other_actions():
    source = {"kind": "observation", "surface": "starting_entity"}
    frontier = EvidenceFrontierBuilder.from_observation_records(
        entries=[{"step_idx": 1, "visible_set_ids": ["S0"]}],
        visible_set_ids=["S0"],
        question="When did Amy Grant become Vince Gill's wife?",
        public_observation_values={
            "Amy Grant": source,
            "Vince Gill": source,
            "gospel music": source,
        },
    )

    resolved = frontier.resolve(
        {
            "kind": "value",
            "value": "gospel music",
            "allowed_sources": ["question", "observation"],
        }
    )

    assert resolved is not None
    assert resolved["kind"] == "observation"
    assert resolved["surface"] == "starting_entity"
    assert "gospel music" in frontier.values["global:public"]["value"]


def test_typed_result_is_projected_without_requiring_shown_nodes():
    record = typed_result_observation_record(
        display_id="S2",
        result={
            "kind": "binding_table",
            "schema": ["entity", "amount", "unit"],
            "items": [
                {"entity": "Q1", "amount": 12, "unit": "kilogram"},
                {"entity": "Q2", "amount": 8, "unit": "kilogram"},
            ],
            "frontier": {
                "fields": ["amount"],
                "qualifiers": ["point in time"],
                "units": ["kilogram"],
            },
        },
    )
    frontier = EvidenceFrontierBuilder.from_observation_records(
        entries=[
            {
                "step_idx": 2,
                "observation_id": "O2",
                "typed_results": [record],
            }
        ],
        visible_set_ids=["S2"],
    )

    assert frontier.set_handles == ("S2",)
    assert "amount" in frontier.fields["set:S2"]
    assert "point in time" in frontier.fields["set:S2"]
    assert "12" in frontier.values["set:S2"]["amount"]
    assert "Q1" in frontier.entities
    assert frontier.resolve(
        {
            "kind": "unit",
            "value": "kilogram",
            "allowed_sources": ["observation"],
        }
    )


def test_truncated_typed_payload_does_not_gain_structured_authority():
    hidden_field = "field_" + ("x" * 1500)
    record = typed_result_observation_record(
        display_id="S3",
        result={
            "kind": "binding_table",
            "schema": [hidden_field],
            "items": [{hidden_field: "visible only in truncated prose"}],
            "frontier": {"fields": [hidden_field]},
        },
    )
    frontier = EvidenceFrontierBuilder.from_observation_records(
        entries=[{"typed_results": [record]}],
        visible_set_ids=["S3"],
    )

    assert "schema" not in record
    assert "preview_items" not in record
    assert "frontier" not in record
    assert frontier.fields.get("set:S3", {}) == {}


def test_source_less_frontier_attestation_round_trips_all_authority():
    source = {"kind": "observation", "observation_id": "O7"}
    original = EvidenceFrontier(
        question="Which 12 kilogram item is in class C?",
        sets={"S0": source},
        entities={"Q1": source},
        unlabeled_entities=("Q2",),
        fields={"set:S0": {"amount": source}},
        values={"set:S0": {"amount": {"12": source}}},
        entity_labels={"set:S0": {"name": {"Q1": "One"}}},
        classes={"C": source},
        buckets_by_set={"S0": {"tb_01": source}},
        units={"kilogram": source},
        surfaces_by_set={
            "S0": {
                "relations": ("rel:amount",),
                "feature_keys": ("amount",),
                "category_ids": ("cat_01",),
            }
        },
        surfaces_by_node={"Q1": {"feature_keys": ("amount",)}},
        visible_values={"Q1": {"amount": ("12",)}},
    )

    restored = EvidenceFrontier.from_dict(
        original.to_dict(include_sources=False)
    )

    assert restored.digest == original.digest
    assert restored.set_handles == ("S0",)
    assert "Q1" in restored.entities
    assert restored.unlabeled_entities == ("Q2",)
    assert "amount" in restored.fields["set:S0"]
    assert "12" in restored.values["set:S0"]["amount"]
    assert restored.entity_labels["set:S0"]["name"]["Q1"] == "One"
    assert "C" in restored.classes
    assert "tb_01" in restored.buckets_by_set["S0"]
    assert "kilogram" in restored.units


def test_evidence_attestation_binds_full_payload_and_authority():
    original = _frontier([_entry()])
    attestation = attest_evidence_frontier(original)

    restored = load_evidence_attestation(attestation)

    assert restored.digest == original.digest
    attestation["frontier"]["question"] = "tampered"
    with pytest.raises(ValueError, match="payload_digest_mismatch"):
        load_evidence_attestation(attestation)


def test_source_less_attestation_preserves_public_typed_result_semantics():
    record = typed_result_observation_record(
        display_id="S0",
        result={"kind": "boolean", "value": True},
        preview_limit=3,
    )
    original = EvidenceFrontierBuilder.from_observation_records(
        question="Is it true?",
        entries=[{"observation_id": "O7", "typed_results": [record]}],
    )

    restored = load_evidence_attestation(attest_evidence_frontier(original))

    source = restored.values["set:S0"]["value"]["True"]
    assert source["result_kind"] == "boolean"
    assert "observation_id" not in source
    assert restored.digest == original.digest


def test_legacy_visible_evidence_is_only_a_frontier_projection():
    source = {"kind": "observation", "observation_id": "O9"}
    frontier = EvidenceFrontier(
        sets={"S0": source},
        entities={"Q1": source},
        fields={
            "set:S0": {"rel:type": source},
            "entity:Q1": {"name": source},
        },
        values={
            "set:S0": {"rel:type": {"Marriage": source, "m.04ztj": source}},
            "entity:Q1": {"name": {"Alice": source}},
        },
        entity_labels={
            "set:S0": {"rel:type": {"m.04ztj": "Marriage"}}
        },
        surfaces_by_set={"S0": {"relations": ("rel:type",)}},
        surfaces_by_node={"Q1": {"relations": ("rel:name",)}},
    )

    projected = frontier.to_legacy_visible_evidence()

    assert projected["visible_set_ids"] == {"S0"}
    assert projected["visible_mids"] == {"Q1"}
    assert projected["visible_rels_by_mid"]["Q1"] == {"rel:name"}
    assert projected["visible_feat_values_by_set"]["S0"]["rel:type"] == {
        "Marriage",
        "m.04ztj",
    }
    assert projected["visible_feat_entity_labels_by_set"]["S0"]["rel:type"] == {
        "m.04ztj": "Marriage"
    }
    assert projected["set_sources"]["S0"] == "O9"
    assert frontier.entity_id_for_visible_label(
        set_id="S0",
        field="rel:type",
        label="Marriage",
    ) == "m.04ztj"
