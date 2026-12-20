"""Runtime taxonomy identity accompanies rows and existing run manifests."""

import copy
from dataclasses import replace

import pytest

from tests.test_schema_graphagent_v2 import _taxonomy, agent_state
from tests.test_sft_schema_transitions_v2 import _rollout
from tot.sft.validation_certificate import (
    bind_schema_disclosure_manifest,
    compact_run_fingerprint,
    schema_disclosure_provenance,
    sha256_json,
)


def test_schema_provenance_binds_actual_policy_and_ontology():
    taxonomy = _taxonomy()
    identity = schema_disclosure_provenance(taxonomy)
    assert identity["schema_disclosure_protocol"] == "tot.schema_disclosure.v2"
    assert identity["taxonomy_digest"] == taxonomy.digest
    assert identity["schema_navigation_policy"] == taxonomy.policy.to_dict()
    changed = schema_disclosure_provenance(replace(
        taxonomy, policy=replace(taxonomy.policy, direct_display_threshold=3),
    ))
    assert changed["taxonomy_digest"] != identity["taxonomy_digest"]
    assert changed["ontology_digest"] == identity["ontology_digest"]
    assert changed["provider_digest"] == identity["provider_digest"]


def test_worker_and_coordinator_bind_identical_manifest_and_reject_mixed_taxonomy():
    base = {"generation_command": ["sft"], "manifest_id": "before-runtime-load"}
    original = copy.deepcopy(base)
    identity = schema_disclosure_provenance(_taxonomy())
    worker = bind_schema_disclosure_manifest(base, identity)
    coordinator = bind_schema_disclosure_manifest(base, identity)
    assert worker == coordinator
    assert bind_schema_disclosure_manifest(worker, identity) == worker
    assert base == original
    assert worker["manifest_id"] == sha256_json({
        key: value for key, value in worker.items() if key != "manifest_id"
    })
    assert compact_run_fingerprint(worker)["taxonomy_digest"] == identity["taxonomy_digest"]
    with pytest.raises(ValueError, match="schema_disclosure_manifest_mismatch"):
        bind_schema_disclosure_manifest(worker, {**identity, "taxonomy_digest": "other"})


def test_sft_rows_reuse_one_cached_runtime_identity(agent_state):
    agent, state = agent_state
    rollout = _rollout(agent, state)
    rollout.run([{"uid": "comparison", "kind": "filter", "filter": {
        "from_set": "S0", "attr": "field.f0", "op": ">", "value": 120,
    }}])
    assert rollout.records
    identity = agent._sft_schema_disclosure_provenance
    for row in rollout.records:
        assert {key: row[key] for key in identity} == identity
    assert not rollout.warning_events
