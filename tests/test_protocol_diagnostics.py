from __future__ import annotations

from tests.test_protocol_authorization import _schema
from tot.protocol.diagnostics import build_protocol_shadow, validate_protocol_shadow
from tot.protocol.evidence import EvidenceFrontier, evidence_source
from tot.protocol.profiles import profile_registry


def test_protocol_shadow_is_stable_and_does_not_mutate_inputs():
    source = evidence_source("observation", observation_id="O1")
    frontier = EvidenceFrontier(
        sets={"S0": source},
        fields={"set:S0": {"people.person.height_meters": source}},
        schema_frontiers=_schema(
            "entity_set", "S0", fields=("people.person.height_meters",),
        ),
        values={
            "set:S0": {
                "people.person.height_meters": {"1.8": source},
            }
        },
    )
    action = {
        "name": "Filter",
        "args": {
            "from_set": "S0",
            "attr": "people.person.height_meters",
            "op": ">",
            "value": "1.8",
        },
    }
    original = {"name": action["name"], "args": dict(action["args"])}
    profile = profile_registry.resolve("CWQ")

    first = build_protocol_shadow(
        action=action,
        frontier=frontier,
        profile=profile,
        runtime_evidence={"result_set": {"set_id": "S1", "size": 1}},
    )
    second = build_protocol_shadow(
        action=action,
        frontier=frontier,
        profile=profile,
        runtime_evidence={"result_set": {"set_id": "S1", "size": 1}},
    )

    assert action == original
    assert first == second
    assert first["shadow_only"] is True
    assert first["authorization_decision"]["allowed"] is True
    assert first["requirements"]
    assert first["diagnostic_digest"]
    assert validate_protocol_shadow(
        first,
        action=action,
        frontier=frontier,
        profile=profile,
        runtime_evidence={"result_set": {"set_id": "S1", "size": 1}},
    )["valid"] is True


def test_protocol_shadow_records_fail_closed_decision_without_raising():
    frontier = EvidenceFrontier(sets={"S0": evidence_source("observation")})
    shadow = build_protocol_shadow(
        action={
            "name": "Filter",
            "args": {
                "from_set": "S0",
                "attr": "missing.field",
                "op": "==",
                "value": "x",
            },
        },
        frontier=frontier,
        profile=profile_registry.resolve("CWQ"),
    )

    assert shadow["authorization_decision"]["allowed"] is False
    assert shadow["decision_source"].endswith(":shadow")
