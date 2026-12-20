"""Public roots bind the teacher, executable frontier, replay and data contracts."""
import copy
import json
from types import SimpleNamespace

import pytest

from tests.test_schema_graphagent_v2 import _taxonomy, agent_state
from tests.test_schema_evidence_v2 import surface, observation
from tests.step_fixtures import step_agent, _run
from tests.test_linear_history_window import _linear, _expand
from tot.runtime_starting_points import (StartingPointPolicy, resolve_starting_point_policy,
    bind_starting_points, provided_class_record, starting_point_policy_from_record,
    check_model_starting_policy, project_runtime_starting_points)
from tot.protocol.evidence import EvidenceFrontier, EvidenceFrontierBuilder
from tot.protocol.authorization import authorize
from tot.protocol.grounding import grounding_planner
from tot.protocol.identity import NAMED_REFERENCE_CONTRACT, SCOPED_NAME_FILTER_CONTRACT
from tot.protocol.dataset_identity import DatasetIdentityGuard, with_schema_dataset_identity
from tot.planner.plan_actions import PlanExecutionView, plan_action_adapter


def roots():
    return bind_starting_points({"anchors": [], "classes": [{"type": "class.c0"}], "entities": []},
                               StartingPointPolicy("provided_roots_v1"))


def fixed_record():
    return provided_class_record(roots(), _taxonomy())


def test_default_and_provided_share_projection_but_not_disclosure(monkeypatch):
    monkeypatch.setenv("TOT_QUESTION_UNDERSTANDING", "legacy")
    bundle = {"linear": [
        {"kind": "retrieve", "retrieve": {"anchor_id": "m.a"}},
        {"kind": "classset", "classset": {"type": "class.c0"}},
        {"kind": "project", "project": {"source": "named_entities", "name": "Utah"}},
        {"kind": "filter", "filter": {"value": "hidden", "attr": "secret"}}]}
    old = resolve_starting_point_policy(environ={"TOT_STARTING_POINT_POLICY": "catalog_v1"})
    new = resolve_starting_point_policy(environ={"TOT_STARTING_POINT_POLICY": "provided_roots_v1"})
    assert old.name == "catalog_v1" and not old.entity_names and new.entity_names
    assert resolve_starting_point_policy(environ={}) == new == StartingPointPolicy()
    projected = project_runtime_starting_points(bundle, {})
    assert "hidden" not in json.dumps(projected) and "secret" not in json.dumps(projected)
    assert bind_starting_points(projected, old)["classes"] == bind_starting_points(projected, new)["classes"]
    assert projected == project_runtime_starting_points(bundle, {})


@pytest.mark.parametrize("switch,value", [
    ("TOT_ANCHOR_POOL_IN_PROMPT", "0"), ("TOT_CLASS_POOL_IN_PROMPT", "0"),
    ("TOT_KQAPRO_ENTITY_POOL_IN_PROMPT", "0"), ("TOT_QUESTION_UNDERSTANDING", "public_rules"),
])
def test_conflicting_configuration_is_rejected(switch, value):
    with pytest.raises(ValueError, match="conflict"):
        resolve_starting_point_policy(environ={"TOT_STARTING_POINT_POLICY": "provided_roots_v1", switch: value})


def test_fixed_class_survives_directory_replacement_without_granting_hidden_schema():
    dynamic = surface("catalog", "classes", field="class.other", capabilities=("class_select",), value_types=(),
                      categories=("group.p2",), next_page="group.p2")
    dynamic = copy.copy(dynamic)
    object.__setattr__(dynamic, "taxonomy_digest", _taxonomy().digest)
    f = EvidenceFrontierBuilder.from_observation_records(
        entries=[observation([dynamic])], provided_classes=fixed_record(), visible_set_ids=["S0"])
    action = {"name": "ClassSet", "args": {"type": "class.c0"}}
    for public in (f, EvidenceFrontier.from_dict(f.to_dict()), EvidenceFrontier.from_dict(f.to_dict(include_sources=False))):
        assert authorize(action, public).allowed
        assert public.provided_class_selection("class.c0")
        assert not public.provided_class_selection("class.other")
        assert public.schema_frontiers["catalog:classes"]["visible_category_ids"] == ["group.p2"]
        assert not authorize({"name": "ClassSet", "args": {"type": "class.c2"}}, public).allowed
        assert not authorize({"name": "ForwardHop", "args": {"from_set": "S0", "rel": "rel.r0"}}, public).allowed
    hidden = EvidenceFrontierBuilder.from_observation_records(
        entries=[observation([dynamic], compressed=True)], provided_classes=fixed_record())
    assert hidden.provided_class_selection("class.c0")
    assert "class.other" not in hidden.schema_frontiers["catalog:classes"]["visible_entry_ids"]


def test_provided_class_teacher_and_runtime_use_same_proof_even_after_ambiguous_lookup():
    f = EvidenceFrontierBuilder.from_observation_records(entries=[], provided_classes=fixed_record(),
        protocol_constants={NAMED_REFERENCE_CONTRACT: {}, SCOPED_NAME_FILTER_CONTRACT: {}})
    f.identity_queries = {"ambiguous": {"kind": "classes", "name": "Class 0", "status": "ambiguous",
        "candidates": [{"public_id": "class.c0", "label": "Class 0"}, {"public_id": "class.c1", "label": "Class 0"}]}}
    step = {"kind": "classset", "classset": {"type": "class.c0", "label": "Class 0"}}
    view = PlanExecutionView(resource_reference_mode="named_v2", identity_queries=f.identity_queries,
                             provided_class_selection=f.provided_class_selection)
    action = plan_action_adapter.materialize(step, view)
    assert action.wire_action == {"name": "ClassSet", "args": {"type": "class.c0"}}
    unlabeled_plan = {"kind": "classset", "classset": {"type": "class.c0"}}
    assert plan_action_adapter.materialize(unlabeled_plan, view).wire_action == action.wire_action
    transition = grounding_planner.plan(action.wire_action, f, semantic_intent=action.semantic_intent)
    assert transition.status == "ready" and transition.next_action == action.wire_action
    assert authorize(action.wire_action, f).allowed
    undisclosed = plan_action_adapter.materialize(step, PlanExecutionView(resource_reference_mode="named_v2"))
    assert undisclosed.wire_action["args"] == {"type": "Class 0", "value_type": "class_name"}


def test_missing_or_non_class_root_is_not_fabricated():
    for identifier in ("missing", "field.f0"):
        points = roots(); points["classes"] = [{"type": identifier}]
        with pytest.raises(ValueError, match="starting_class_unavailable"):
            provided_class_record(points, _taxonomy())


def test_bound_projection_rejects_mode_switch_and_tampering():
    original = roots()
    assert bind_starting_points(original, StartingPointPolicy("provided_roots_v1")) == original
    with pytest.raises(ValueError, match="policy_mismatch"):
        bind_starting_points(original, resolve_starting_point_policy(environ={"TOT_STARTING_POINT_POLICY": "catalog_v1"}))
    original["classes"].append({"type": "class.c1"})
    with pytest.raises(ValueError, match="digest_mismatch"):
        bind_starting_points(original, StartingPointPolicy("provided_roots_v1"))


@pytest.mark.parametrize("mode", ["catalog_v1", "provided_roots_v1"])
def test_conversion_guard_and_model_contract_round_trip(tmp_path, mode):
    source = {"starting_point_policy": mode}
    row = with_schema_dataset_identity(source, {"conversations": []})
    guard = DatasetIdentityGuard(); guard.observe(row)
    # Per-question roots do not affect dataset-wide policy identity.
    guard.observe({**row, "runtime_starting_points": {"digest": "another-question"}})
    path = tmp_path / "data_manifest.json"
    path.write_text(json.dumps({"dataset_identity": guard.summary()}))
    assert check_model_starting_policy(str(tmp_path), mode)["status"] == "verified"
    other = "catalog_v1" if mode == "provided_roots_v1" else "provided_roots_v1"
    with pytest.raises(ValueError, match="policy_mismatch"):
        guard.observe({**row, "starting_point_policy": other})
    with pytest.raises(ValueError, match="policy_mismatch"):
        check_model_starting_policy(str(tmp_path), other)
    assert check_model_starting_policy(str(tmp_path), other, allow_migration=True)["status"] == "migration"
    assert check_model_starting_policy("server-alias", mode, manifest_path=str(path))["status"] == "verified"
    assert starting_point_policy_from_record({}) == "legacy_unknown"
    assert check_model_starting_policy("old-alias", mode)["status"] == "unverified"


@pytest.mark.parametrize("source_version", ["public_runtime_configuration_v4", "public_runtime_configuration_v5"])
def test_runtime_configuration_restores_mode_without_changing_old_category_semantics(monkeypatch, source_version):
    from tot.runtime_contract import capture_runtime_configuration, validate_runtime_configuration, source_runtime_environment, _configuration_digest
    monkeypatch.delenv("TOT_STARTING_POINT_POLICY", raising=False)
    assert resolve_starting_point_policy().provided
    agent = SimpleNamespace(starting_point_policy=StartingPointPolicy("provided_roots_v1"), category_reference_mode="label_v1")
    cfg = capture_runtime_configuration(agent)
    with source_runtime_environment(cfg):
        assert resolve_starting_point_policy().provided
    legacy = copy.deepcopy(cfg)
    legacy["version"] = source_version
    if source_version == "public_runtime_configuration_v4":
        legacy["environment"].pop("TOT_STARTING_POINT_POLICY")
    else:
        legacy["environment"]["TOT_STARTING_POINT_POLICY"] = "catalog_v1"
    legacy.pop("digest"); legacy["digest"] = _configuration_digest(legacy)
    with source_runtime_environment(legacy):
        assert resolve_starting_point_policy().name == "catalog_v1"
        assert validate_runtime_configuration(legacy)["environment"]["TOT_CATEGORY_REFERENCE_MODE"] == "label_v1"
    assert resolve_starting_point_policy().provided
    assert starting_point_policy_from_record({"runtime_configuration": legacy}) == "catalog_v1"
    assert starting_point_policy_from_record({}) == "legacy_unknown"
