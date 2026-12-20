import pytest
from types import SimpleNamespace

from tot.runtime_contract import (
    HistoryPolicy,
    LEGACY_PLAN_AWARE_20260816,
    ONLINE_ORACLE_FREE_V1,
    _configuration_digest,
    capture_runtime_configuration,
    history_policy_from_record,
    resolve_runtime_contract,
    validate_runtime_configuration,
)


def test_runtime_contract_defaults_to_oracle_free(monkeypatch):
    monkeypatch.delenv("TOT_RUNTIME_CONTRACT", raising=False)

    contract = resolve_runtime_contract()

    assert contract.name == ONLINE_ORACLE_FREE_V1
    assert contract.oracle_plan_runtime is False
    assert contract.preserve_requested_set_ids is False
    assert contract.empty_set_relation_surface == "backend_schema"
    assert contract.implicit_filter_icontains_fallback is False


def test_pre_aug17_alias_selects_complete_legacy_contract(monkeypatch):
    monkeypatch.setenv("TOT_RUNTIME_CONTRACT", "pre_20260817")

    contract = resolve_runtime_contract()

    assert contract.name == LEGACY_PLAN_AWARE_20260816
    assert contract.oracle_plan_runtime is True
    assert contract.preserve_requested_set_ids is True
    assert contract.relation_ordering == "plan_forced_keep"
    assert contract.set_relation_surface_policy == "dataset_default"
    assert contract.empty_set_relation_surface == "none"
    assert contract.implicit_filter_icontains_fallback is True


def test_unknown_runtime_contract_fails_closed():
    with pytest.raises(ValueError, match="Unknown TOT_RUNTIME_CONTRACT"):
        resolve_runtime_contract("unversioned-experiment")


def test_normal_training_metadata_from_previous_runtime_versions_is_readable():
    policy = HistoryPolicy("linear_window_v2", 2)
    current = capture_runtime_configuration(SimpleNamespace(
        history_policy=policy, context_compress_window=2, context_compress_trigger=0,
    ))
    prior = {
        "version": "public_runtime_configuration_v5",
        "arguments": current["arguments"],
        "environment": current["environment"].copy(),
        "tokenization": current["tokenization"],
        "history_policy": policy.to_dict(),
    }
    prior["digest"] = _configuration_digest(prior)

    assert history_policy_from_record({"history_policy": prior["history_policy"],
                                       "runtime_configuration": prior}) == policy
    assert validate_runtime_configuration(prior)["environment"] == current["environment"]

    prior.pop("digest")
    prior["environment"]["UNDECLARED_SETTING"] = "1"
    prior["digest"] = _configuration_digest(prior)
    with pytest.raises(ValueError, match="runtime_configuration_environment_mismatch"):
        validate_runtime_configuration(prior)
