from __future__ import annotations

import copy
import json
import os
from collections import Counter
from pathlib import Path

import pytest

from tot.agent.schema_catalog_provider_v2 import KQAProSchemaCatalogProviderV2
from tot.ontology.schema_taxonomy import semantic_path_prefixes


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "tot/ontology/kqapro_class_semantic_paths_v2.json"


@pytest.fixture(scope="module")
def concepts():
    kb = Path(os.environ.get("KQAPRO_KB_PATH", ROOT / "data/kqapro/kb.json"))
    if not kb.is_file():
        pytest.skip("Install the KQA Pro benchmark to test the real class catalog")
    return json.loads(kb.read_text())["concepts"]


def test_semantic_artifact_is_data_only_and_assigns_each_root_once(concepts):
    artifact = json.loads(ARTIFACT.read_text())
    prefixes = semantic_path_prefixes(artifact)
    roots = {key for key, info in concepts.items() if not info["instanceOf"]}
    assert roots <= set(prefixes) <= set(concepts)
    assert len(roots) == 429
    assert len(prefixes) - len(roots) == 28
    assert len({parts[0].key for parts in prefixes.values()}) == 6
    assert all(len(parts) == 2 for parts in prefixes.values())
    assert prefixes["Q515"][1].label == "Cities, settlements and neighborhoods"
    assert prefixes["Q5"][1].label == "People, identities and occupations"
    assert prefixes["Q229390"][1].label == "Film, television, broadcasting and news media"
    assert prefixes["Q12136"][1].label == "Diseases, medicines and clinical care"
    for group in artifact["groups"]:
        assert len(group["children"]) <= 6


@pytest.fixture(scope="module")
def real_provider(concepts):
    return KQAProSchemaCatalogProviderV2(concepts=concepts)


def test_real_concepts_get_two_semantic_levels_before_label_ranges(real_provider):
    taxonomy = real_provider.taxonomy()
    artifact = json.loads(ARTIFACT.read_text())
    root = taxonomy.category("kqapro.class.class_select")
    labels = {taxonomy.category(key).label for key in root.child_ids}
    assert labels == {group["label"] for group in artifact["groups"]}
    for root_id in root.child_ids:
        category = taxonomy.category(root_id)
        expected = next(group for group in artifact["groups"] if group["label"] == category.label)
        assert {taxonomy.category(key).label for key in category.child_ids} == {
            item["label"] for item in expected["children"]
        }
    class_ids = {entry.public_id for entry in taxonomy.entries if entry.capabilities == ("class_select",)}
    assert len(class_ids) == 794
    memberships = Counter(key for category in taxonomy.categories for key in category.entry_ids if key in class_ids)
    assert memberships == Counter(class_ids)
    assert real_provider.artifact_metadata["concept_semantic_root_count"] == 429
    assert real_provider.artifact_metadata["concept_semantic_cut_point_count"] == 28
    assert len(real_provider.artifact_metadata["concept_semantic_artifact_digest"]) == 64


def test_class_supplement_does_not_change_existing_feature_ownership(real_provider):
    original = KQAProSchemaCatalogProviderV2().taxonomy()
    complete = real_provider.taxonomy()
    for entry in original.entries:
        assert complete.entry(entry.public_id) == entry
        for capability in entry.capabilities:
            assert complete.path_for(entry.public_id, capability) == original.path_for(entry.public_id, capability)
    for category in original.categories:
        assert complete.category(category.category_id) == category


@pytest.mark.parametrize("entry,expected,forbidden", [
    ("Q638", "Music, recordings and instruments", "Physical quantities, astronomy and natural phenomena"),
    ("Q8341", "Music, recordings and instruments", "Physical quantities, astronomy and natural phenomena"),
    ("Q7397", "Computing, software and digital systems", "Organizations, industries and associations"),
    ("Q9135", "Computing, software and digital systems", "Organizations, industries and associations"),
    ("Q8458", "Government, law and political organization", "Film, television, broadcasting and news media"),
    ("Q93184", "Literature, visual art and creative works", "Film, television, broadcasting and news media"),
    ("Q349", "Sports, games, teams and competitions", "Actions, processes and incidents"),
])
def test_semantic_cut_point_replaces_remote_ancestor_topic(real_provider, concepts, entry, expected, forbidden):
    taxonomy = real_provider.taxonomy()
    labels = [taxonomy.category(key).label for key in taxonomy.path_for(entry, "class_select")]
    assert expected in labels
    assert forbidden not in labels
    # This only affects navigation: the original schema entry/source digest
    # still describes the original ontology parent relationship.
    assert real_provider._concepts[entry]["instanceOf"] == tuple(sorted(concepts[entry]["instanceOf"]))


@pytest.mark.parametrize("mutation,reason", [
    (lambda a: a.update(format_version=2), "version_invalid"),
    (lambda a: a["groups"][0]["children"][0].update(source_keys="Q515 Q515"), "source_duplicate"),
    (lambda a: a["groups"][0].update(label="Other"), "uninformative_label"),
    (lambda a: a["groups"][0].update(source_keys="Q515"), "branch_invalid"),
    (lambda a: a["groups"].append(copy.deepcopy(a["groups"][0])), "group_invalid"),
])
def test_invalid_semantic_artifact_fails_closed(mutation, reason):
    artifact = json.loads(ARTIFACT.read_text())
    mutation(artifact)
    with pytest.raises(ValueError, match=reason):
        semantic_path_prefixes(artifact)


def test_large_new_concept_forest_requires_assignment_instead_of_alphabet_root():
    concepts = {f"unknown-{i}": {"name": f"Unassigned concept {i}", "instanceOf": []} for i in range(21)}
    with pytest.raises(ValueError, match="kqapro_concept_semantic_path_missing"):
        KQAProSchemaCatalogProviderV2(concepts=concepts).taxonomy()


def test_small_custom_concept_hierarchy_does_not_require_new_artifact():
    provider = KQAProSchemaCatalogProviderV2(concepts={
        "fixture-animal": {"name": "Animal", "instanceOf": []},
        "fixture-cat": {"name": "Cat", "instanceOf": ["fixture-animal"]},
    })
    taxonomy = provider.taxonomy()
    assert taxonomy.path_for("fixture-cat", "class_select")
    assert provider.artifact_metadata["concept_semantic_root_count"] == 0
