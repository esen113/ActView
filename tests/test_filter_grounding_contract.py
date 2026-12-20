from dataclasses import replace

from tot.protocol.authorization import (
    FILTER_GROUNDING_CONTRACT_VERSION,
    EvidenceFrontier,
    authorize_filter_grounding,
)
from tot.protocol.grounding import grounding_planner
from tests.test_schema_evidence_v2 import surface, evidence


def _public_frontier(**kwargs):
    """These unit fixtures explicitly display their declared schema fields.

    Project exact public schema through the v2 owner; bare legacy fields alone
    no longer confer authority. Numeric fixtures must declare their datatype
    here too, not smuggle it into authority through the action being checked.
    """
    result = EvidenceFrontier(**kwargs)
    surfaces = []
    types = kwargs.get("property_types") or {}
    for scope, fields in (kwargs.get("fields") or {}).items():
        scoped = []
        for field in fields:
            datatype = str((types.get(field) or {}).get("datatype") or "")
            kind, scope_id = scope.split(":", 1)
            scoped.append(surface(
                "entity_set" if kind == "set" else "entity", scope_id,
                field=field, value_types=(datatype,) if datatype else (),
            ))
        if scoped:
            ids = tuple(entry.public_id for row in scoped for entry in row.entries)
            surfaces.append(replace(
                scoped[0], visible_entry_ids=ids, direct_entry_ids=ids,
                entries=tuple(entry for row in scoped for entry in row.entries),
                bindings=tuple(binding for row in scoped for binding in row.bindings),
            ))
    result.schema_frontiers.update(evidence(*surfaces).schema_frontiers)
    return result


OBS = {"kind": "observation", "observation_id": "O1"}


def _frontier(*, question="Which item started after 2012?"):
    return _public_frontier(
        question=question,
        question_temporal_values=("2012",),
        sets={"S0": OBS},
        entities={},
        fields={"set:S0": {"project.start_date": OBS}},
        property_types={"project.start_date": {"datatype": "datetime", **OBS}},
        values={"set:S0": {"project.start_date": {"2011": OBS, "2012": OBS}}},
        protocol_constants={},
    )


def test_scalar_filter_requires_set_field_and_value_evidence():
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "project.start_date",
            "op": ">=",
            "value": "2012",
        },
    }

    result = authorize_filter_grounding(action, _frontier())

    assert result["valid"] is True
    assert result["requirements_complete"] is True
    assert result["contract_version"] == FILTER_GROUNDING_CONTRACT_VERSION
    assert result["uses_backend_probe"] is False
    assert result["uses_gold_plan"] is False


def test_scalar_filter_authorizes_an_exact_day_from_a_question_slash_date():
    action = {"name": "Filter", "args": {
        "from_set": "S0",
        "attr": "project.start_date",
        "op": "==",
        "value": "1969-01-03",
        "value_type": "http://www.w3.org/2001/XMLSchema#date",
    }}
    frontier = _frontier(question="Which project started on 01/03/1969?")

    result = authorize_filter_grounding(action, frontier)

    assert result["valid"] is True
    proof = next(row["source"] for row in result["requirements"] if row["id"] == "args.value")
    assert proof["kind"] == "question"
    assert result["uses_gold_plan"] is False


def test_instance_of_filter_keeps_class_requirement_for_catalog_navigation():
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "pred:instance_of",
            "op": "==",
            "value": "video game",
        },
    }
    frontier = _public_frontier(
        question="How many video games are spin-offs?",
        sets={"S0": OBS},
        fields={"set:S0": {"pred:instance_of": OBS}},
        property_types={"pred:instance_of": {"datatype": "entity_reference", **OBS}},
    )

    result = authorize_filter_grounding(action, frontier)

    assert result["valid"] is False
    assert result["reason"] == "setop_class_not_visible"
    requirement = next(
        item for item in result["requirements"] if item["id"] == "args.value"
    )
    assert requirement["kind"] == "class"
    assert requirement["allowed_sources"] == ["observation"]


def test_hidden_scalar_value_fails_without_manufacturing_a_target_feature_probe():
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "project.start_date",
            "op": ">=",
            "value": "1999",
        },
    }

    result = authorize_filter_grounding(action, _frontier())

    assert result["valid"] is False
    assert result["reason"] == "setop_value_not_visible"
    assert result["unresolved_requirements"] == ["args.value"]
    plan = grounding_planner.plan(action, _frontier())
    assert not plan.ready
    assert not plan.prerequisites


def test_value_can_come_from_another_visible_context_object():
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "project.start_date",
            "op": ">=",
            "value": "1999",
        },
    }
    frontier = _public_frontier(
        question="Which project started after the reference event?",
        sets={"S0": OBS, "S1": OBS},
        entities={},
        fields={"set:S0": {"project.start_date": OBS}},
        property_types={"project.start_date": {"datatype": "datetime", **OBS}},
        values={"set:S1": {"event.year": {"1999": OBS}}},
        protocol_constants={},
    )

    result = authorize_filter_grounding(action, frontier)

    assert result["valid"] is True
    value_requirement = next(
        item for item in result["requirements"] if item["id"] == "args.value"
    )
    assert value_requirement["source"]["scope"] == "set:S1"
    assert value_requirement["source"]["scope_match"] is False


def test_question_value_matching_does_not_accept_accidental_substrings():
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "country.code",
            "op": "==",
            "value": "us",
        },
    }
    frontier = _public_frontier(
        question="Which musical work qualifies?",
        sets={"S0": OBS},
        entities={},
        fields={"set:S0": {"country.code": OBS}},
        property_types={"country.code": {"datatype": "string", **OBS}},
        values={},
        protocol_constants={},
    )

    result = authorize_filter_grounding(action, frontier)

    assert result["valid"] is False
    assert result["reason"] == "setop_value_not_visible"


def test_public_float_type_accepts_question_value_with_storage_noise():
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "measurement.value",
            "op": "==",
            "value": "19.20000076293945",
            "value_type": "type.float",
        },
    }
    frontier = _public_frontier(
        question="Which item has a value of 19.2?",
        sets={"S0": OBS},
        fields={"set:S0": {"measurement.value": OBS}},
        property_types={"measurement.value": {"datatype": "type.float", **OBS}},
    )

    result = authorize_filter_grounding(action, frontier)

    assert result["valid"] is True
    requirement = next(item for item in result["requirements"] if item["id"] == "args.value")
    assert requirement["datatype"] == "type.float"
    assert requirement["source"]["equivalence"] == "typed_numeric"


def test_public_property_range_supplies_numeric_equivalence_without_plan_metadata():
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "measurement.population",
            "op": "==",
            "value": "2.916e+06",
        },
    }
    frontier = _public_frontier(
        question="Which place has population 2916000?",
        sets={"S0": OBS},
        fields={"set:S0": {"measurement.population": OBS}},
        property_types={
            "measurement.population": {
                "datatype": "type.float",
                "kind": "observation",
            }
        },
    )

    result = authorize_filter_grounding(action, frontier)

    assert result["valid"] is True
    requirement = next(item for item in result["requirements"] if item["id"] == "args.value")
    assert requirement["datatype_source"] == "public_property_range"
    assert result["uses_gold_plan"] is False


def test_typed_integer_accepts_equivalent_visible_decimal_form():
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "stat.rank",
            "op": "==",
            "value": "82",
            "value_type": "type.int",
        },
    }
    frontier = _public_frontier(
        question="Which item has the shown rank?",
        sets={"S0": OBS},
        fields={"set:S0": {"stat.rank": OBS}},
        values={"set:S0": {"stat.rank": {"82.0": OBS}}},
        property_types={"stat.rank": {"datatype": "type.int", **OBS}},
    )

    assert authorize_filter_grounding(action, frontier)["valid"] is True


def test_public_integer_range_preserves_zero_as_question_evidence():
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "meteorology.season.major_storms",
            "op": "==",
            "value": 0,
        },
    }
    frontier = _public_frontier(
        question="Which season had 0 major storms?",
        sets={"S0": OBS},
        fields={"set:S0": {"meteorology.season.major_storms": OBS}},
        property_types={
            "meteorology.season.major_storms": {
                "datatype": "type.int",
                "kind": "observation",
            }
        },
    )

    result = authorize_filter_grounding(action, frontier)

    assert result["valid"] is True
    requirement = next(item for item in result["requirements"] if item["id"] == "args.value")
    assert requirement["source"]["kind"] == "question"


def test_numeric_equivalence_rejects_material_difference_and_text_identifiers():
    numeric = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "measurement.value",
            "op": "==",
            "value": "19.2",
            "value_type": "type.float",
        },
    }
    assert authorize_filter_grounding(
        numeric,
        _public_frontier(
            question="Which item has a value of 19.3?",
            sets={"S0": OBS},
            fields={"set:S0": {"measurement.value": OBS}},
            property_types={"measurement.value": {"datatype": "type.float", **OBS}},
        ),
    )["valid"] is False

    identifier = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "catalog.code",
            "op": "==",
            "value": "0012",
            "value_type": "type.text",
        },
    }
    assert authorize_filter_grounding(
        identifier,
        _public_frontier(
            question="Which item has code 12?",
            sets={"S0": OBS},
            fields={"set:S0": {"catalog.code": OBS}},
            property_types={"catalog.code": {"datatype": "type.text", **OBS}},
        ),
    )["valid"] is False


def test_dynamic_overlap_requires_every_reference_in_one_frontier():
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S4",
            "attr": "overlap",
            "op": "",
            "value": [
                "position.from",
                "position.to",
                "reference_interval",
                "reference_interval",
            ],
            "dynamic_bounds": {
                "reference_set": "S0",
                "anchor_id": "m.event",
                "start_attr": "event.start",
                "end_attr": "event.end",
                "start_op": "<",
                "end_op": ">",
            },
            "overlap_ops": ["<", ">"],
        },
    }
    frontier = _public_frontier(
        question="Who served during the event?",
        sets={"S0": OBS, "S4": OBS},
        entities={"m.event": {"kind": "observation", "surface": "starting_id"}},
        fields={
            "set:S4": {"position.from": OBS, "position.to": OBS},
            "set:S0": {"event.start": OBS, "event.end": OBS},
        },
        property_types={key: {"datatype": "datetime", **OBS}
                        for key in ("position.from", "position.to", "event.start", "event.end")},
        values={},
        protocol_constants={},
    )

    result = authorize_filter_grounding(action, frontier)

    assert result["valid"] is True
    assert result["requirements_complete"] is True
    assert {item["id"] for item in result["requirements"]} >= {
        "args.dynamic_bounds.reference_set",
        "args.dynamic_bounds.anchor_id",
        "args.dynamic_bounds.start_attr",
        "args.dynamic_bounds.end_attr",
    }


def test_dynamic_overlap_rejects_hidden_anchor_without_backend_lookup():
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S4",
            "attr": "overlap",
            "op": "",
            "value": ["position.from", "position.to", "reference_interval", "reference_interval"],
            "dynamic_bounds": {
                "reference_set": "S0",
                "anchor_id": "m.hidden",
                "start_attr": "event.start",
                "end_attr": "event.end",
            },
        },
    }
    frontier = _public_frontier(
        question="Who served during the event?",
        sets={"S0": OBS, "S4": OBS},
        entities={},
        fields={
            "set:S4": {"position.from": OBS, "position.to": OBS},
            "set:S0": {"event.start": OBS, "event.end": OBS},
        },
        property_types={key: {"datatype": "datetime", **OBS}
                        for key in ("position.from", "position.to", "event.start", "event.end")},
        values={},
        protocol_constants={},
    )

    result = authorize_filter_grounding(action, frontier)

    assert result["valid"] is False
    assert result["reason"] == "filter_anchor_not_visible"
    assert "args.dynamic_bounds.anchor_id" in result["unresolved_requirements"]


def test_as_of_dataset_requires_a_public_resolved_constant():
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "overlap",
            "op": "",
            "value": ["membership.from", "membership.to", "as_of_dataset", "as_of_dataset"],
        },
    }
    base = _public_frontier(
        question="Who is currently a member?",
        sets={"S0": OBS},
        entities={},
        fields={"set:S0": {"membership.from": OBS, "membership.to": OBS}},
        property_types={key: {"datatype": "datetime", **OBS} for key in ("membership.from", "membership.to")},
        values={},
        protocol_constants={},
    )
    assert authorize_filter_grounding(action, base)["reason"] == (
        "filter_protocol_constant_unavailable"
    )

    public = _public_frontier(
        question=base.question,
        sets=base.sets,
        entities={},
        fields=base.fields,
        property_types=base.property_types,
        values={},
        protocol_constants={
            "as_of_dataset": {
                "kind": "protocol",
                "name": "dataset_snapshot_date",
                "resolved_value": "2015-08-10",
            }
        },
    )
    assert authorize_filter_grounding(action, public)["valid"] is True


def test_declared_missing_policy_is_a_protocol_option_without_granting_value_evidence():
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "project.start_date",
            "op": ">=",
            "value": "2012",
            "missing_policy": "include",
        },
    }

    result = authorize_filter_grounding(action, _frontier())

    assert result["valid"] is True
    policy = next(row for row in result['requirements'] if row['id'] == 'args.missing_policy')
    assert policy['kind'] == 'protocol_option' and policy['source']['kind'] == 'protocol'
    action['args']['value'] = '1999'
    hidden = authorize_filter_grounding(action, _frontier())
    assert not hidden['valid'] and 'args.value' in hidden['unresolved_requirements']
    action['args']['missing_policy'] = 'invented'
    assert authorize_filter_grounding(action, _frontier())['reason'] == 'filter_missing_policy_invalid'


def test_nondefault_missing_policy_requires_declared_backend_semantics():
    from tot.protocol.authorization import authorize
    from tot.protocol.profiles import profile_registry
    action = {'name': 'Filter', 'args': {'from_set': 'S0', 'attr': 'project.start_date',
        'op': '>=', 'value': '2012', 'missing_policy': 'include'}}
    assert authorize(action, _frontier(), profile=profile_registry.resolve('CWQ')).allowed
    for dataset in ('KQAPro', 'LCQuAD2'):
        result = authorize(action, _frontier(), profile=profile_registry.resolve(dataset))
        assert not result.allowed and result.reason == 'filter_missing_policy_backend_unsupported'


def test_hidden_execution_metadata_is_not_a_filter_argument():
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "project.start_date",
            "op": ">=",
            "value": "2012",
            "resolved_value": "2012-01-01",
        },
    }

    result = authorize_filter_grounding(action, _frontier())

    assert result["valid"] is False
    assert result["reason"] == "setop_grounding_unknown_argument"
    assert result["unknown_arguments"] == ["resolved_value"]
