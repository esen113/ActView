from __future__ import annotations

import os
import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional
from tot.protocol.identity import RESOURCE_REFERENCE_MODES


ONLINE_ORACLE_FREE_V1 = "online_oracle_free_v1"
LEGACY_PLAN_AWARE_20260816 = "legacy_plan_aware_20260816"


@dataclass(frozen=True)
class RuntimeContract:
    name: str
    oracle_plan_runtime: bool
    preserve_requested_set_ids: bool
    relation_ordering: str
    set_relation_surface_policy: str
    empty_set_relation_surface: str
    implicit_filter_icontains_fallback: bool


_CONTRACTS = {
    ONLINE_ORACLE_FREE_V1: RuntimeContract(
        name=ONLINE_ORACLE_FREE_V1,
        oracle_plan_runtime=False,
        preserve_requested_set_ids=False,
        relation_ordering="online_backend",
        set_relation_surface_policy="dataset_default",
        empty_set_relation_surface="backend_schema",
        implicit_filter_icontains_fallback=False,
    ),
    LEGACY_PLAN_AWARE_20260816: RuntimeContract(
        name=LEGACY_PLAN_AWARE_20260816,
        oracle_plan_runtime=True,
        preserve_requested_set_ids=True,
        relation_ordering="plan_forced_keep",
        set_relation_surface_policy="dataset_default",
        empty_set_relation_surface="none",
        implicit_filter_icontains_fallback=True,
    ),
}

_ALIASES = {
    "": ONLINE_ORACLE_FREE_V1,
    "default": ONLINE_ORACLE_FREE_V1,
    "online": ONLINE_ORACLE_FREE_V1,
    "oracle_free": ONLINE_ORACLE_FREE_V1,
    "legacy": LEGACY_PLAN_AWARE_20260816,
    "legacy_20260816": LEGACY_PLAN_AWARE_20260816,
    "pre_20260817": LEGACY_PLAN_AWARE_20260816,
}


def resolve_runtime_contract(value: Optional[str] = None) -> RuntimeContract:
    raw = os.getenv("TOT_RUNTIME_CONTRACT", "") if value is None else value
    key = str(raw or "").strip().lower()
    key = _ALIASES.get(key, key)
    contract = _CONTRACTS.get(key)
    if contract is None:
        allowed = ", ".join(sorted(_CONTRACTS))
        raise ValueError(
            f"Unknown TOT_RUNTIME_CONTRACT={raw!r}; expected one of: {allowed}"
        )
    return contract


@dataclass(frozen=True)
class HistoryPolicy:
    name: str = "legacy"
    window: int = 0

    @property
    def linear(self) -> bool:
        return self.name in {"linear_window_v1", "linear_window_v2"}

    @property
    def retain_attempts(self) -> bool:
        return self.name == "linear_window_v2"

    def to_dict(self):
        return {"name": self.name, "window": self.window}


def resolve_history_policy(value=None, *, window=None) -> HistoryPolicy:
    name = str(os.getenv("TOT_HISTORY_POLICY", "legacy") if value is None else value).strip()
    if name not in {"legacy", "linear_window_v1", "linear_window_v2"}:
        raise ValueError("unknown_history_policy:" + name)
    linear = HistoryPolicy(name).linear
    if window is None:
        window = os.getenv("CONTEXT_COMPRESS_WINDOW", "2" if linear else "0")
    window = int(window)
    if window < (1 if linear else 0):
        raise ValueError("history_policy_invalid_window")
    return HistoryPolicy(name, window)


def history_policy_for_arguments(arguments, *, environ=None):
    """Resolve the effective constructor/manifest policy in one place."""
    env = os.environ if environ is None else environ
    requested = (arguments.get("context_compress_window", 0) if isinstance(arguments, dict)
                 else getattr(arguments, "context_compress_window", 0))
    return resolve_history_policy(env.get("TOT_HISTORY_POLICY", "legacy"),
                                  window=env.get("CONTEXT_COMPRESS_WINDOW", requested or 0))


# Public execution/presentation settings only. Credentials, endpoints, model
# weights, logging paths and offline labels never belong in this contract.
def resource_reference_mode():
    mode = os.getenv("TOT_RESOURCE_REFERENCE_MODE", "id").strip().lower()
    if mode not in RESOURCE_REFERENCE_MODES:
        raise ValueError("resource_reference_mode_invalid")
    return mode


def category_reference_mode():
    from tot.protocol.category_references import CATEGORY_REFERENCE_MODES
    value = os.getenv("TOT_CATEGORY_REFERENCE_MODE", "label_v1").strip()
    if value not in CATEGORY_REFERENCE_MODES:
        raise ValueError("category_reference_mode_invalid")
    return value


RUNTIME_CONFIGURATION_VERSION = "public_runtime_configuration_v6"
RUNTIME_ENV_KEYS = tuple("""
TOT_RUNTIME_CONTRACT TOT_ORACLE_PLAN_RUNTIME TOT_QUESTION_UNDERSTANDING
TOT_THOUGHT_MODE TOT_THOUGHT_PLACEHOLDER TOT_NEUTRAL_THOUGHT
TOT_THOUGHT_NONCE TOT_ALLOW_DUP_THOUGHT TOT_ENABLE_THINKING
TOT_CLIP_PROMPT_TOKENS TOT_PROMPT_OVERFLOW TOT_MAX_NEW_TOKENS TOT_CLIP_HEAD
TOT_OBSERVATION_STYLE
TOT_RETRIEVE_ANCHOR_POOL TOT_ANCHOR_POOL_IN_PROMPT TOT_CLASS_POOL_IN_PROMPT
TOT_KQAPRO_ENTITY_POOL_IN_PROMPT TOT_ENABLE_CLASSSET
TOT_SET_ID_MODE TOT_STRICT_BYSTEP_WRITE TOT_SET_REGISTRY_ALL_IN_PROMPT
TOT_SET_RELATION_SURFACE_POLICY TOT_ENABLE_REL_FILTER TOT_REL_FILTER_FUTURE_HOPS
TOT_REL_GROUPING_BACKEND TOT_REL_GROUP_LEAF_BUDGET TOT_REL_GROUP_MAX_DEPTH
TOT_DISABLE_RELATION_GROUPING TOT_DISABLE_RELATION_EXPAND_TRANSACTION_COMPRESS
TOT_PLAN_COLLAPSE_HELPERS TOT_SET_OP_DETAIL_MAX_NODES TOT_HOP_SRC_INLINE_MAX_NODES
TOT_EXPAND_MAX_STEPS TOT_LARGE_SET_GATE_MIN_SIZE TOT_EVIDENCE_FINISH_GATE
TOT_FINAL_GUESS_ON_BUDGET TOT_ENFORCE_FINISH_ONLY
CONTEXT_COMPRESS_WINDOW CONTEXT_COMPRESS_TRIGGER
FB_HOP_PER_STEP_LIMIT FB_MAX_TRIPLES_PER_NODE FB_LIST_PRED_LIMIT
""".split())
_V1_RUNTIME_ENV_KEYS = RUNTIME_ENV_KEYS
_V2_RUNTIME_ENV_KEYS = (*RUNTIME_ENV_KEYS, "TOT_HISTORY_POLICY")
_V3_RUNTIME_ENV_KEYS = (*_V2_RUNTIME_ENV_KEYS, "TOT_RESOURCE_REFERENCE_MODE")
_V4_RUNTIME_ENV_KEYS = (*_V3_RUNTIME_ENV_KEYS, "TOT_CATEGORY_REFERENCE_MODE")
RUNTIME_ENV_KEYS = (*_V4_RUNTIME_ENV_KEYS, "TOT_STARTING_POINT_POLICY")
RUNTIME_ARGUMENTS = (
    "max_steps", "stage_budget", "reason_max", "json_max", "thought_mode",
    "allow_duplicate_thought", "context_compress_window", "context_compress_trigger",
    "relation_filter_mode", "enable_relation_filter", "disable_relation_filter",
    "oracle_plan_runtime", "hide_plan_hints", "max_hops", "max_combo",
    "large_set_gate_min_size", "set_id_remap", "enforce_finish_only",
    "repeated_error_stop_n",
    "index_dir", "retrieval_index_digest",
)


def _configuration_digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


def capture_runtime_configuration(agent):
    """Export the settings actually used by online execution for offline replay."""
    args = getattr(agent, "args", None)
    arguments = {key: getattr(args, key) for key in RUNTIME_ARGUMENTS
                 if hasattr(args, key)}
    if getattr(getattr(agent, "starting_point_policy", None), "query_retrieval", False):
        arguments["index_dir"] = str(getattr(args, "index_dir", "") or "")
        arguments["retrieval_index_digest"] = agent._retrieval_index_digest
    else:
        arguments.pop("index_dir", None)
        arguments.pop("retrieval_index_digest", None)
    for key, attr in (("max_steps", "max_steps"), ("stage_budget", "stage_budget"),
                      ("repeated_error_stop_n", "repeated_error_stop_n"),
                      ("reason_max", "REASON_MAX"), ("json_max", "JSON_MAX"),
                      ("thought_mode", "thought_mode"),
                      ("allow_duplicate_thought", "allow_duplicate_thought"),
                      ("context_compress_window", "context_compress_window"),
                      ("context_compress_trigger", "context_compress_trigger"),
                      ("oracle_plan_runtime", "oracle_plan_runtime")):
        if hasattr(agent, attr):
            arguments[key] = getattr(agent, attr)
    llm = getattr(agent, "llm", None)
    tokenizer = getattr(llm, "tokenizer", None) or getattr(llm, "tok", None)
    tokenization = {}
    if tokenizer is not None:
        from tot.protocol.tokens import token_contract
        tokenization = {
            "tokenizer": token_contract.tokenizer_identity(tokenizer),
            "max_len": int(getattr(llm, "max_len", 0) or 0),
            "max_new_tokens": int(getattr(llm, "max_new_tokens", 0) or 0),
            "enable_thinking": getattr(llm, "enable_thinking", None),
        }
    history = getattr(agent, "history_policy", HistoryPolicy())
    environment = dict(getattr(agent, "_runtime_environment", capture_runtime_environment()))
    environment["TOT_HISTORY_POLICY"] = history.name
    environment["TOT_RESOURCE_REFERENCE_MODE"] = getattr(agent, "resource_reference_mode", "id")
    environment["TOT_CATEGORY_REFERENCE_MODE"] = getattr(agent, "category_reference_mode", "id")
    from tot.runtime_starting_points import StartingPointPolicy
    environment["TOT_STARTING_POINT_POLICY"] = getattr(agent, "starting_point_policy", StartingPointPolicy()).name
    if history.linear:
        environment["CONTEXT_COMPRESS_WINDOW"] = str(history.window)
        environment["CONTEXT_COMPRESS_TRIGGER"] = "0"
    payload = {"version": RUNTIME_CONFIGURATION_VERSION, "arguments": arguments,
               "tokenization": tokenization,
               "history_policy": history.to_dict(), "environment": environment}
    return {**payload, "digest": _configuration_digest(payload)}


def capture_runtime_environment():
    return {key: os.environ.get(key) for key in RUNTIME_ENV_KEYS}


def _read_history_policy(value):
    if not isinstance(value, dict):
        raise ValueError("dataset_history_policy_invalid")
    policy = resolve_history_policy(value.get("name", "invalid"), window=value.get("window"))
    if value != policy.to_dict():
        raise ValueError("dataset_history_policy_mismatch")
    return policy


def history_policy_from_record(record):
    """Read attested history identity at data boundaries; unmarked is legacy."""
    declarations = []
    for container in (record, *(record.get(key) or {} for key in
            ("schema_disclosure", "dataset_identity", "metadata"))):
        if not isinstance(container, dict):
            raise ValueError("dataset_history_policy_invalid")
        if container.get("history_policy") is not None:
            declarations.append(container["history_policy"])
    for configuration in (record.get("runtime_configuration"),
            (record.get("runtime_input_contract") or {}).get("runtime_configuration")):
        if configuration:
            declarations.append(validate_runtime_configuration(configuration)["history_policy"])
    result = None
    for value in declarations:
        policy = _read_history_policy(value)
        if result is not None and policy != result:
            raise ValueError("dataset_history_policy_mismatch")
        result = policy
    if result is None and record.get("schema_version") == "sft_validation_run_manifest_v1":
        # Old manifests predate this policy and must remain legacy, even when
        # read under a strict process environment.
        env = {**(record.get("environment") or {}), "TOT_HISTORY_POLICY": "legacy"}
        return history_policy_for_arguments(record.get("generation_args") or {}, environ=env)
    return result or HistoryPolicy()


def validate_runtime_configuration(value):
    if not isinstance(value, dict) or value.get("version") not in {
            RUNTIME_CONFIGURATION_VERSION, "public_runtime_configuration_v1", "public_runtime_configuration_v2", "public_runtime_configuration_v3", "public_runtime_configuration_v4", "public_runtime_configuration_v5"}:
        raise ValueError("runtime_configuration_version_missing_or_unsupported")
    payload = {key: value[key] for key in ("version", "arguments", "environment", "tokenization")}
    legacy = value["version"] == "public_runtime_configuration_v1"
    if not legacy:
        payload["history_policy"] = value.get("history_policy")
    if value.get("digest") != _configuration_digest(payload):
        raise ValueError("runtime_configuration_digest_mismatch")
    if set(payload["arguments"]) - set(RUNTIME_ARGUMENTS):
        raise ValueError("runtime_configuration_unknown_argument")
    expected_env = (_V1_RUNTIME_ENV_KEYS if legacy else _V2_RUNTIME_ENV_KEYS
                    if value["version"] == "public_runtime_configuration_v2" else _V3_RUNTIME_ENV_KEYS
                    if value["version"] == "public_runtime_configuration_v3" else _V4_RUNTIME_ENV_KEYS
                    if value["version"] == "public_runtime_configuration_v4" else RUNTIME_ENV_KEYS)
    if set(payload["environment"]) != set(expected_env):
        raise ValueError("runtime_configuration_environment_mismatch")
    if any(v is not None and not isinstance(v, str) for v in payload["environment"].values()):
        raise ValueError("runtime_configuration_invalid_environment")
    if any(not isinstance(v, (str, int, float, bool, type(None)))
           for v in payload["arguments"].values()):
        raise ValueError("runtime_configuration_invalid_argument")
    if legacy:
        payload = {**payload, "environment": {**payload["environment"], "TOT_HISTORY_POLICY": "legacy"},
                   "history_policy": HistoryPolicy(window=int(payload["arguments"].get("context_compress_window", 0))).to_dict()}
    else:
        policy = payload["history_policy"] or {}
        resolved = _read_history_policy(policy)
        if (payload["environment"]["TOT_HISTORY_POLICY"] != resolved.name
                or (value["version"] == RUNTIME_CONFIGURATION_VERSION and resolved.to_dict() != policy)):
            raise ValueError("runtime_configuration_history_policy_mismatch")
        payload["history_policy"] = resolved.to_dict()
        if resolved.linear and (payload["arguments"].get("context_compress_window") != resolved.window
                or payload["environment"]["CONTEXT_COMPRESS_WINDOW"] != str(resolved.window)
                or payload["arguments"].get("context_compress_trigger") != 0
                or payload["environment"]["CONTEXT_COMPRESS_TRIGGER"] != "0"):
            raise ValueError("runtime_configuration_history_window_mismatch")
    if value["version"] in {"public_runtime_configuration_v1", "public_runtime_configuration_v2"}:
        payload["environment"] = {**payload["environment"], "TOT_RESOURCE_REFERENCE_MODE": "id"}
    if value["version"] in {"public_runtime_configuration_v1", "public_runtime_configuration_v2", "public_runtime_configuration_v3"}:
        payload["environment"] = {**payload["environment"], "TOT_CATEGORY_REFERENCE_MODE": "id"}
    if value["version"] in {"public_runtime_configuration_v1", "public_runtime_configuration_v2",
                            "public_runtime_configuration_v3", "public_runtime_configuration_v4"}:
        payload["environment"] = {**payload["environment"], "TOT_STARTING_POINT_POLICY": "catalog_v1"}
    from tot.runtime_starting_points import resolve_starting_point_policy
    resolve_starting_point_policy(environ=payload["environment"])
    from tot.protocol.category_references import CATEGORY_REFERENCE_MODES
    if payload["environment"]["TOT_CATEGORY_REFERENCE_MODE"] not in CATEGORY_REFERENCE_MODES | {None}:
        raise ValueError("category_reference_mode_invalid")
    if payload["environment"]["TOT_RESOURCE_REFERENCE_MODE"] not in RESOURCE_REFERENCE_MODES | {None}:
        raise ValueError("resource_reference_mode_invalid")
    return payload


@contextmanager
def source_runtime_environment(configuration):
    """Replay the captured public settings, restoring the caller on exit."""
    payload = validate_runtime_configuration(configuration)
    previous = {key: os.environ.get(key) for key in RUNTIME_ENV_KEYS}
    def apply(values):
        for key, value in values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    try:
        apply(payload["environment"])
        yield dict(payload["arguments"])
    finally:
        apply(previous)


def assert_runtime_configuration_matches(source, agent):
    expected = validate_runtime_configuration(source)
    actual = validate_runtime_configuration(capture_runtime_configuration(agent))
    differences = []
    if expected["history_policy"] != actual["history_policy"]:
        differences.append("history_policy")
    for section in ("environment", "arguments"):
        for key, value in expected[section].items():
            if actual[section].get(key) != value:
                differences.append(section + "." + key)
    expected_tokens = dict(expected["tokenization"])
    actual_tokens = dict(actual["tokenization"])
    for values in (expected_tokens, actual_tokens):
        if "tokenizer" in values:
            values["tokenizer"] = {k: v for k, v in values["tokenizer"].items() if k != "name_or_path"}
    if expected_tokens != actual_tokens:
        differences.append("tokenization")
    if differences:
        raise ValueError("source_runtime_configuration_mismatch:" + ",".join(differences))


def resource_reference_mode_from_record(record):
    """Bind the name-reference contract at dataset and replay boundaries."""
    declarations = []
    for container in (record, *(record.get(key) or {} for key in ("metadata", "dataset_identity", "schema_disclosure"))):
        if container.get("resource_reference_mode") is not None:
            declarations.append(container["resource_reference_mode"])
    for configuration in (record.get("runtime_configuration"),
                          (record.get("runtime_input_contract") or {}).get("runtime_configuration")):
        if configuration:
            declarations.append(validate_runtime_configuration(configuration)["environment"]["TOT_RESOURCE_REFERENCE_MODE"] or "id")
    if any(mode not in RESOURCE_REFERENCE_MODES for mode in declarations) or len(set(declarations)) > 1:
        raise ValueError("dataset_resource_reference_mode_conflict")
    return declarations[0] if declarations else "id"


def category_reference_mode_from_record(record):
    from tot.protocol.category_references import CATEGORY_REFERENCE_MODES
    declarations = []
    for container in (record, *(record.get(key) or {} for key in ("metadata", "dataset_identity", "schema_disclosure"))):
        if container.get("category_reference_mode") is not None:
            declarations.append(container["category_reference_mode"])
    for configuration in (record.get("runtime_configuration"),
                          (record.get("runtime_input_contract") or {}).get("runtime_configuration")):
        if configuration:
            declarations.append(validate_runtime_configuration(configuration)["environment"]["TOT_CATEGORY_REFERENCE_MODE"] or "id")
    if any(mode not in CATEGORY_REFERENCE_MODES for mode in declarations) or len(set(declarations)) > 1:
        raise ValueError("dataset_category_reference_mode_conflict")
    return declarations[0] if declarations else "id"
