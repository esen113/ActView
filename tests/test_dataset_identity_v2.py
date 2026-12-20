"""Dataset-boundary checks only: no download, model loading or training."""

from copy import deepcopy
from dataclasses import replace
import json
import sys

import pytest

from tot.protocol.catalog import SCHEMA_DISCLOSURE_VERSION
from tot.protocol.dataset_identity import (
    DATASET_IDENTITY_VERSION, DatasetIdentityGuard,
    schema_dataset_identity, with_schema_dataset_identity, schema_disclosure_provenance,
)
from tot.sft.download_and_prepare_sft import merge_and_convert, package_chat_episodes
from tot.sft import train_qlora_sft
from tests.test_download_and_prepare_sft import _Tokenizer, _row, _write


def _identity(provider="freebase", taxonomy="taxonomy-a"):
    return {
        "schema_disclosure_protocol": SCHEMA_DISCLOSURE_VERSION,
        "provider_id": provider,
        "taxonomy_digest": taxonomy,
        "provider_digest": f"provider-{provider}",
        "provider_source_digest": f"source-{provider}",
        "ontology_digest": f"ontology-{provider}",
        "schema_navigation_policy": {"direct_display_threshold": 20, "max_depth": 4},
    }


def _v2_row(qid="q1", state="short", *, provider="freebase", taxonomy="taxonomy-a"):
    return {**_row(qid, state), **_identity(provider, taxonomy)}


def test_unmarked_data_is_explicitly_legacy_and_conversion_is_non_mutating():
    source, output = _row("q1", "s"), {"conversations": [{"from": "user", "value": "s"}]}
    originals = deepcopy((source, output))
    converted = with_schema_dataset_identity(source, output)
    assert converted["dataset_identity"] == {
        "identity_version": DATASET_IDENTITY_VERSION, "schema_disclosure_protocol": "legacy",
    }
    assert (source, output) == originals
    guard = DatasetIdentityGuard()
    guard.observe(source)
    guard.observe(converted)
    assert guard.summary()["row_count"] == 2
    assert guard.summary()["schema_disclosure_protocol"] == "legacy"


def test_actual_top_level_nested_manifest_and_converted_identity_roundtrip():
    provenance = _identity()
    expected = {"identity_version": DATASET_IDENTITY_VERSION, **provenance}
    manifest = {"schema_disclosure_protocol": SCHEMA_DISCLOSURE_VERSION,
                "schema_disclosure": provenance}
    assert schema_dataset_identity(manifest) == expected
    converted = with_schema_dataset_identity(provenance, {"conversations": []})
    assert schema_dataset_identity(json.loads(json.dumps(converted))) == expected
    converted["dataset_identity"]["schema_navigation_policy"]["max_depth"] = 99
    assert provenance["schema_navigation_policy"]["max_depth"] == 4


def test_provenance_moved_owner_preserves_original_digest_semantics_including_unicode():
    from tot.sft import validation_certificate
    from tests.test_schema_graphagent_v2 import _taxonomy

    taxonomy = _taxonomy()
    taxonomy = replace(taxonomy, provider_id="公开 provider", source_digest="来源 digest",
                       entries=(replace(taxonomy.entries[0], label="名称 café"), *taxonomy.entries[1:]))
    assert validation_certificate.schema_disclosure_provenance is schema_disclosure_provenance
    assert schema_disclosure_provenance(taxonomy) == {
        "schema_disclosure_protocol": taxonomy.schema_version,
        "taxonomy_digest": taxonomy.digest,
        "provider_id": taxonomy.provider_id,
        "provider_digest": validation_certificate.sha256_json({
            "provider_id": taxonomy.provider_id, "source_digest": taxonomy.source_digest,
        }),
        "provider_source_digest": taxonomy.source_digest,
        "ontology_digest": validation_certificate.sha256_json([entry.to_dict() for entry in taxonomy.entries]),
        "schema_navigation_policy": taxonomy.policy.to_dict(),
    }


@pytest.mark.parametrize("source,reason", [
    ({"schema_disclosure_protocol": SCHEMA_DISCLOSURE_VERSION}, "incomplete:provider_id"),
    ({"schema_disclosure_protocol": SCHEMA_DISCLOSURE_VERSION, "provider_id": "freebase"},
     "incomplete:taxonomy_digest"),
    ({"taxonomy_digest": "orphan"}, "incomplete:schema_disclosure_protocol"),
    ({"dataset_identity": []}, "invalid:dataset_identity"),
    ({"dataset_identity": {"identity_version": "unknown", "schema_disclosure_protocol": "legacy"}},
     "identity_version_unsupported"),
    ({"schema_disclosure_protocol": "legacy", "provider_id": "pretend"},
     "legacy_with_schema_metadata"),
])
def test_partial_or_invalid_markers_are_not_promoted_to_valid_v2(source, reason):
    with pytest.raises(ValueError, match=reason):
        schema_dataset_identity(source)


def test_conflicting_redundant_declarations_and_output_identity_fail_closed():
    row = {**_identity(), "dataset_identity": _identity(taxonomy="other")}
    with pytest.raises(ValueError, match="conflicting_declarations:taxonomy_digest"):
        schema_dataset_identity(row)
    with pytest.raises(ValueError, match="output_mismatch"):
        with_schema_dataset_identity(_identity(), {"dataset_identity": _identity(taxonomy="other")})


@pytest.mark.parametrize("other", [{}, {"schema_disclosure_protocol": "tot.schema_disclosure.v1"}])
@pytest.mark.parametrize("reverse", [False, True])
def test_protocol_mix_rejected_in_either_order_and_failed_observe_is_atomic(other, reverse):
    first, second = (other, _identity()) if reverse else (_identity(), other)
    guard = DatasetIdentityGuard()
    guard.observe(first)
    before = guard.summary()
    with pytest.raises(ValueError, match="dataset_schema_protocol_mismatch:input-b:2"):
        guard.observe(second, source="input-b:2")
    assert guard.summary() == before


def test_explicit_old_protocol_can_be_loaded_alone_without_becoming_v2():
    guard = DatasetIdentityGuard()
    guard.observe({"schema_disclosure_protocol": "tot.schema_disclosure.v1"})
    assert guard.summary()["schema_disclosure_protocol"] == "tot.schema_disclosure.v1"


@pytest.mark.parametrize("key,new_value", [
    ("taxonomy_digest", "other-taxonomy"), ("ontology_digest", "other-ontology"),
    ("provider_digest", "other-provider-recipe"), ("provider_source_digest", "other-source"),
    ("schema_navigation_policy", {"direct_display_threshold": 10, "max_depth": 4}),
])
def test_same_provider_cannot_silently_change_its_identity(key, new_value):
    guard = DatasetIdentityGuard()
    guard.observe(_identity())
    with pytest.raises(ValueError, match=f"provider_identity_mismatch:freebase:{key}"):
        guard.observe({**_identity(), key: new_value})
    assert guard.summary()["row_count"] == 1


def test_different_providers_bind_separate_taxonomies_under_one_protocol():
    guard = DatasetIdentityGuard()
    guard.observe(_identity())
    guard.observe(_identity("kqapro", "taxonomy-b"))
    summary = guard.summary()
    assert summary["row_count"] == 2
    assert set(summary["providers"]) == {"freebase", "kqapro"}
    assert summary["providers"]["kqapro"]["taxonomy_digest"] == "taxonomy-b"
    summary["providers"]["freebase"]["taxonomy_digest"] = "mutated"
    assert guard.summary()["providers"]["freebase"]["taxonomy_digest"] == "taxonomy-a"


@pytest.mark.parametrize("row", [_row("q1", "s"), _v2_row()])
def test_plain_chat_converter_preserves_real_or_legacy_identity(tmp_path, row):
    source, merged, chat = (tmp_path / name for name in ("in.jsonl", "merged.jsonl", "chat.jsonl"))
    _write(source, [row])
    merge_and_convert([source], merged_path=merged, chat_path=chat, system_text="system")
    converted, = [json.loads(line) for line in chat.read_text().splitlines()]
    assert schema_dataset_identity(converted) == schema_dataset_identity(row)
    assert converted["conversations"][1]["value"] == row["state"]
    assert json.loads(merged.read_text()) == row


@pytest.mark.parametrize("second", [_row("q2", "s"), _v2_row("q2", taxonomy="other")])
def test_plain_converter_rejects_mix_before_overwriting_existing_outputs(tmp_path, second):
    source, merged, chat = (tmp_path / name for name in ("in.jsonl", "merged.jsonl", "chat.jsonl"))
    _write(source, [_v2_row(), second])
    merged.write_text("existing merged")
    chat.write_text("existing chat")
    with pytest.raises(ValueError, match="dataset_schema_(protocol|provider_identity)_mismatch"):
        merge_and_convert([source], merged_path=merged, chat_path=chat, system_text="")
    assert merged.read_text() == "existing merged" and chat.read_text() == "existing chat"


def test_episode_manifest_describes_only_actual_accepted_output(tmp_path):
    source, chat = tmp_path / "in.jsonl", tmp_path / "chat.jsonl"
    _write(source, [_v2_row("keep"), _v2_row("drop", "x" * 300, provider="kqapro", taxonomy="taxonomy-b")])
    report = package_chat_episodes([source], chat_path=chat, tokenizer=_Tokenizer(), max_seq_len=150)
    converted, = [json.loads(line) for line in chat.read_text().splitlines()]
    assert schema_dataset_identity(converted) == schema_dataset_identity(_v2_row())
    assert report["dataset_identity"]["row_count"] == report["accepted_rows"] == 1
    assert set(report["dataset_identity"]["providers"]) == {"freebase"}
    assert report["input_dataset_identity"]["row_count"] == 2
    assert set(report["input_dataset_identity"]["providers"]) == {"freebase", "kqapro"}
    persisted = json.loads(chat.with_suffix(".jsonl.manifest.json").read_text())
    assert persisted["dataset_identity"] == report["dataset_identity"]


def test_all_rejected_episode_package_has_no_fabricated_output_identity(tmp_path):
    source, chat = tmp_path / "in.jsonl", tmp_path / "chat.jsonl"
    _write(source, [_v2_row(state="x" * 300)])
    report = package_chat_episodes([source], chat_path=chat, tokenizer=_Tokenizer(), max_seq_len=150)
    assert chat.read_text() == ""
    assert report["dataset_identity"]["row_count"] == report["accepted_rows"] == 0
    assert report["dataset_identity"]["providers"] == {}
    assert report["dataset_identity"]["schema_disclosure_protocol"] == ""


@pytest.mark.parametrize("second", [_row("q2", "x" * 300), _v2_row("q2", "x" * 300, taxonomy="other")])
def test_episode_input_check_cannot_be_bypassed_by_a_row_later_rejected_for_length(tmp_path, second):
    source, chat = tmp_path / "in.jsonl", tmp_path / "chat.jsonl"
    _write(source, [_v2_row(), second])
    with pytest.raises(ValueError, match="dataset_schema_(protocol|provider_identity)_mismatch"):
        package_chat_episodes([source], chat_path=chat, tokenizer=_Tokenizer(), max_seq_len=150)
    assert not chat.exists()


def _stub_dataset_reads(monkeypatch, rows_by_path):
    def load(kind, *, data_files, split):
        assert kind == "json" and split == "train"
        return deepcopy(rows_by_path[data_files])
    monkeypatch.setattr(train_qlora_sft, "load_dataset", load)
    monkeypatch.setattr(train_qlora_sft, "concatenate_datasets", lambda parts: sum(parts, []))


@pytest.mark.parametrize("rows", [[{}], [{}, {}], [_identity(), _identity("kqapro", "taxonomy-b")]])
def test_training_loader_accepts_legacy_alone_or_explicit_compatible_multi_provider(monkeypatch, rows):
    paths = [f"input-{index}" for index in range(len(rows))]
    _stub_dataset_reads(monkeypatch, {path: [row] for path, row in zip(paths, rows)})
    assert train_qlora_sft.load_tot_jsonl(paths) == rows
    _parts, summary = train_qlora_sft._load_tot_jsonl_parts(paths)
    assert summary["row_count"] == len(rows)


@pytest.mark.parametrize("second", [{}, _identity(taxonomy="other"),
                                   {"schema_disclosure_protocol": "tot.schema_disclosure.v1"}])
@pytest.mark.parametrize("same_file", [False, True])
def test_training_loader_rejects_conflicts_within_and_across_files(monkeypatch, second, same_file):
    sources = {"input": [_identity(), second]} if same_file else {"input": [_identity()], "other": [second]}
    _stub_dataset_reads(monkeypatch, sources)
    with pytest.raises(ValueError, match="dataset_schema_(protocol|provider_identity)_mismatch"):
        train_qlora_sft.load_tot_jsonl(list(sources))


def test_active_training_main_checks_identity_before_tokenizer_or_model_loading(monkeypatch, tmp_path):
    _stub_dataset_reads(monkeypatch, {"input": [_identity(), {}]})
    monkeypatch.setattr(sys, "argv", ["train_qlora_sft", "--data", "input", "--out", str(tmp_path / "out")])
    monkeypatch.setattr(train_qlora_sft, "set_seed", lambda _: None)
    def unexpected_load(*args, **kwargs):
        pytest.fail("invalid dataset must fail before tokenizer/model loading")
    monkeypatch.setattr(train_qlora_sft.AutoTokenizer, "from_pretrained", unexpected_load)
    monkeypatch.setattr(train_qlora_sft.AutoModelForCausalLM, "from_pretrained", unexpected_load)
    with pytest.raises(ValueError, match="dataset_schema_protocol_mismatch"):
        train_qlora_sft.main()
    assert not (tmp_path / "out").exists()
