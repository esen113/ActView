from dataclasses import replace

import pytest

from tot.protocol.profiles import (
    ProfileBackendMismatchError,
    RELATION_VISIBILITY_SCHEMA_FRONTIER,
    SCHEMA_DISCLOSURE_PROTOCOL_V1,
    SCHEMA_DISCLOSURE_PROTOCOL_V2,
    SchemaDisclosureConfig,
    SchemaDisclosureDeployment,
    UnknownProfileError,
    profile_registry,
)


def test_four_primary_profiles_resolve_aliases_and_capabilities():
    assert profile_registry.resolve("CWQ").plan_adapter == "freebase_sql2linear"
    assert profile_registry.resolve("websp").key == "webqsp"
    assert profile_registry.resolve("Grail_QA").relation_surface == "schema_augmented_v1"
    assert "fact_qualifiers" in profile_registry.resolve("KQA-Pro").capabilities


def test_profile_resolution_fails_closed_for_unknown_dataset_or_backend():
    with pytest.raises(UnknownProfileError, match="unknown_benchmark_profile"):
        profile_registry.resolve("new-benchmark-with-no-contract")
    with pytest.raises(ProfileBackendMismatchError, match="profile_backend_mismatch"):
        profile_registry.resolve("CWQ", backend="kqapro")


def test_profile_digest_is_stable():
    assert profile_registry.digest() == profile_registry.digest()
    assert len(profile_registry.resolve("CWQ").digest()) == 64


def test_backend_only_resolution_requires_a_unique_profile_owner():
    assert profile_registry.resolve_unique_backend("kqapro").key == "kqapro"
    with pytest.raises(UnknownProfileError, match="backend_profile_not_unique"):
        profile_registry.resolve_unique_backend("freebase_sparql")


def test_action_availability_is_profile_owned():
    cwq = profile_registry.resolve("CWQ")
    grail = profile_registry.resolve("GrailQA")
    kqa = profile_registry.resolve("KQAPro")

    assert cwq.supports_action("Count", capability="count_empty")
    assert not cwq.supports_action("ClassSet", capability="class_set")
    assert grail.supports_action("ClassSet", capability="class_set")
    assert kqa.supports_action("MatchFact", capability="typed_actions")
    assert profile_registry.resolve("LC-QuAD2").supports_action(
        "PathHop",
        capability="typed_actions",
    )


def test_freebase_filter_fields_use_public_schema_frontier():
    for dataset in ("CWQ", "WebQSP", "GrailQA"):
        profile = profile_registry.resolve(dataset)
        assert profile.relation_visibility_mode(
            "Filter",
            attr="common.topic.notable_types",
        ) == RELATION_VISIBILITY_SCHEMA_FRONTIER


@pytest.mark.parametrize(
    "dataset,provider,artifact",
    [
        (
            dataset,
            "freebase_public_ontology_v2",
            "repo:tot/ontology/freebase_schema_taxonomy_v2.json",
        )
        for dataset in ("CWQ", "WebQSP", "GrailQA")
    ]
    + [
        (
            "KQA-Pro",
            "kqapro_schema_catalog_v2",
            "repo:tot/ontology/catalogs/kqapro_qwen3_8b_leaf8_v1/taxonomy.json",
        ),
    ],
)
def test_primary_schema_declarations_use_one_active_v2_provider(
    dataset, provider, artifact,
):
    declaration = profile_registry.resolve(dataset).schema_disclosure
    assert declaration.active.protocol == SCHEMA_DISCLOSURE_PROTOCOL_V2
    assert declaration.active.provider == provider
    assert declaration.active.taxonomy_artifact == artifact
    assert declaration.active.taxonomy_digest == ""
    assert declaration.shadow is None


def test_wikidata_schema_declaration_remains_v1():
    declaration = profile_registry.resolve("LC-QuAD2").schema_disclosure
    assert declaration.active.protocol == SCHEMA_DISCLOSURE_PROTOCOL_V1
    assert declaration.active.provider == "wikidata_schema_surface_v1"
    assert declaration.active.taxonomy_artifact == "builtin:wikidata_runtime_schema_v1"
    assert declaration.shadow is None


def test_schema_disclosure_v2_fails_closed_without_provider_or_artifact():
    with pytest.raises(ValueError, match="schema_disclosure_provider_missing"):
        SchemaDisclosureDeployment(
            protocol=SCHEMA_DISCLOSURE_PROTOCOL_V2,
            provider="",
            taxonomy_artifact="repo:taxonomy.json",
        )
    with pytest.raises(
        ValueError,
        match="schema_disclosure_v2_taxonomy_artifact_missing",
    ):
        SchemaDisclosureDeployment(
            protocol=SCHEMA_DISCLOSURE_PROTOCOL_V2,
            provider="schema_provider_v2",
            taxonomy_digest="0" * 64,
        )


def test_schema_disclosure_contract_participates_in_profile_digest():
    profile = profile_registry.resolve("CWQ")
    changed = replace(
        profile,
        schema_disclosure=SchemaDisclosureConfig(
            active=replace(
                profile.schema_disclosure.active,
                taxonomy_artifact="builtin:freebase_public_ontology_alternate",
            )
        ),
    )

    assert profile.digest() != changed.digest()
    assert len(profile.schema_disclosure.digest()) == 64


def test_runner_environment_does_not_select_schema_disclosure(monkeypatch):
    before = profile_registry.resolve("KQA-Pro").schema_disclosure
    monkeypatch.setenv("TOT_CATALOG_PROVIDER_MODE", "disabled")
    monkeypatch.setenv("TOT_SCHEMA_DISCLOSURE_PROTOCOL", "unregistered_v99")
    assert profile_registry.resolve("KQA-Pro").schema_disclosure == before
