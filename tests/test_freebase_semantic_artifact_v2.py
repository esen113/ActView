from __future__ import annotations

import copy
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from tot.agent import catalog_provider
from tot.ontology import freebase_schema_taxonomy as freebase_paths
from tot.ontology.freebase_schema import load_freebase_schema
from tot.ontology.schema_taxonomy import semantic_path_prefixes
from tot.protocol.catalog import (
    SCHEMA_DISCLOSURE_VERSION,
    SchemaBinding,
    SchemaNavigator,
    SchemaView,
)
from tot.protocol.profiles import SCHEMA_DISCLOSURE_PROTOCOL_V2, profile_registry
from tot.sft.validation_certificate import schema_disclosure_provenance, sha256_json


ROOT = Path(__file__).resolve().parents[1]
ONTOLOGY = ROOT / "tot/ontology"


@pytest.fixture(scope="module")
def artifact():
    return freebase_paths.load_freebase_schema_taxonomy_artifact()


@pytest.fixture(scope="module")
def ontology():
    return load_freebase_schema(ONTOLOGY)


@pytest.fixture(scope="module")
def entries(ontology):
    return catalog_provider.freebase_schema_entries(ontology)


@pytest.fixture(scope="module")
def prefixes(artifact, ontology, entries):
    parents = catalog_provider.freebase_navigation_parents(ontology)
    return freebase_paths.freebase_semantic_prefixes(entries, parents, artifact)


@pytest.fixture(scope="module")
def taxonomy(ontology):
    return catalog_provider.freebase_schema_taxonomy(ontology)


def test_actual_shared_loader_and_provider_need_no_database(entries, taxonomy):
    # A fresh process prevents previously imported backend modules or test
    # doubles from hiding an accidental DB dependency in the schema owner.
    script = """
import builtins
import json
import sys

original_import = builtins.__import__
def offline_import(name, *args, **kwargs):
    if name == 'tot.agent.fb_graph_funcs' or name.split('.')[0] in {
        'pyodbc', 'pymysql', 'SPARQLWrapper',
    }:
        raise AssertionError('database import during ontology enumeration: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = offline_import
def offline_audit(event, args):
    if event == 'socket.connect':
        raise AssertionError('network connection during ontology enumeration')
sys.addaudithook(offline_audit)

from tot.ontology.freebase_schema import load_freebase_schema
from tot.agent.catalog_provider import freebase_schema_entries, freebase_schema_taxonomy
snapshot = load_freebase_schema(sys.argv[1])
entries = freebase_schema_entries(snapshot)
taxonomy = freebase_schema_taxonomy(snapshot)
print(json.dumps({'entries': len(entries), 'digest': taxonomy.digest}))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(ONTOLOGY)],
        cwd=ROOT, capture_output=True, text=True, check=True, timeout=60,
    )
    assert json.loads(result.stdout) == {"entries": len(entries), "digest": taxonomy.digest}
    assert len(entries) > 30_000


def test_artifact_assignments_are_unique_and_exist_in_actual_ontology(artifact, entries):
    # The shared reader rejects duplicate source keys even across branches.
    assignments = semantic_path_prefixes(artifact)
    sources = {freebase_paths.freebase_semantic_source(entry) for entry in entries}
    namespaces = {source.rsplit(".", 1)[0] for source in sources}
    assert len(artifact["groups"]) == 7
    assert {group["key"] for group in artifact["groups"]} == {
        "places", "society", "culture", "science", "technology", "activities",
        "source-namespaces",
    }
    for group in artifact["groups"]:
        assert len(group.get("children", ())) <= 7
    assert assignments["policy:original_namespace"][0].key == "source-namespaces"
    assert len(assignments["policy:original_namespace"]) == 1
    for key, parts in assignments.items():
        kind, identifier = key.split(":", 1)
        if kind == "namespace":
            assert identifier in namespaces, key
        elif kind == "source":
            assert identifier in sources, key
        else:
            assert key == "policy:original_namespace"
        if kind != "policy":
            assert len(parts) == 2, key
            assert parts[0].key != "source-namespaces", key

    duplicate = copy.deepcopy(artifact)
    leaf = duplicate["groups"][0]["children"][0]
    leaf["source_keys"].append(leaf["source_keys"][0])
    with pytest.raises(ValueError, match="source_duplicate"):
        semantic_path_prefixes(duplicate)


def test_every_canonical_entry_has_one_bounded_owner_and_protected_prefix(
    artifact, entries, prefixes, taxonomy,
):
    assert taxonomy.entries == entries
    assert taxonomy.policy.to_dict() == {
        "direct_display_threshold": 20,
        "leaf_entry_budget": 8,
        "max_semantic_depth": 5,
        "max_children_per_category": 7,
        "page_size": 8,
    }
    assert artifact["max_pages_per_leaf"] == 4
    memberships = Counter(
        entry_id for category in taxonomy.categories for entry_id in category.entry_ids
    )
    assert memberships == Counter(entry.public_id for entry in entries)
    root_labels = {group["label"] for group in artifact["groups"]}
    observed_labels = set()
    for root_id in taxonomy.root_ids:
        root = taxonomy.category(root_id)
        if root.child_ids:
            # A capability only exposes topics with applicable entries.
            labels = {taxonomy.category(key).label.split(" / ")[0] for key in root.child_ids}
            assert labels <= root_labels
            observed_labels.update(labels)
        else:
            # Full declarations can expose a small combined capability root
            # (the same ID is both a class and a property). Small roots are
            # displayed directly, not padded with empty semantic categories.
            assert root.entry_ids and len(root.entry_ids) <= taxonomy.policy.leaf_entry_budget
    assert observed_labels == root_labels
    for category in taxonomy.categories:
        assert len(category.child_ids) <= 7
        assert len(category.entry_ids) <= 8
        assert len(category.page_ids) <= 4
        assert not (category.entry_ids and (category.child_ids or category.page_ids))
        if category.page_ids:
            assert not category.child_ids
            pages = [taxonomy.category(key) for key in category.page_ids]
            assert all(page.is_page and page.parent_id == category.category_id for page in pages)
            assert [page.page_index for page in pages] == list(range(1, len(pages) + 1))
        if category.is_page:
            assert not category.child_ids and not category.page_ids
    for entry in entries:
        paths = {taxonomy.path_for(entry.public_id, capability) for capability in entry.capabilities}
        assert len(paths) == 1, entry.public_id
        path = next(iter(paths))
        categories = [taxonomy.category(key) for key in path]
        assert entry.public_id in categories[-1].entry_ids
        assert sum(not category.is_page for category in categories[1:]) <= 5
        if len(categories) == 1:
            continue  # A directly displayed small root needs no category prefix.
        prefix = prefixes[freebase_paths.freebase_semantic_source(entry)]
        assert len(prefix) in (1, 2)
        # Single-child levels can share a displayed label with their child.
        visible = [label for category in categories[1:]
                   for label in category.label.split(" / ")]
        expected = [part.label for part in prefix]
        if len(visible) < len(expected):
            assert not categories[-1].is_page
        assert visible[:len(expected)] == expected[:len(visible)], entry.public_id


def test_actual_provider_is_deterministic_under_reversed_input(ontology, taxonomy, monkeypatch):
    reordered = copy.deepcopy(ontology)
    reordered.type_parents = {
        key: list(reversed(values))
        for key, values in reversed(list(ontology.type_parents.items()))
    }
    for name in ("property_domain_map", "property_range_map", "reverse_map"):
        setattr(reordered, name, dict(reversed(list(getattr(ontology, name).items()))))
    entry_loader = catalog_provider.freebase_schema_entries
    monkeypatch.setattr(
        catalog_provider, "freebase_schema_entries",
        lambda snapshot: tuple(reversed(entry_loader(snapshot))),
    )
    rebuilt = catalog_provider.freebase_schema_taxonomy(reordered)
    assert rebuilt.digest == taxonomy.digest
    assert rebuilt.to_dict() == taxonomy.to_dict()


@pytest.mark.parametrize("entry_id,expected_topic", [
    ("film.actor", "culture/screen"),
    ("film.film.initial_release_date", "culture/screen"),
    ("education.school", "society/education"),
    ("education.school.ministry_of_education_no", "society/education"),
    ("type.lang.iso639", "culture/language"),
    ("medicine.medical_specialty", "science/medicine"),
    ("medicine.drug", "science/medicine"),
    ("people.person", "society/people"),
    ("tv.tv_program", "culture/screen"),
    ("base.schemastaging.plural_form", "culture/language"),
    ("base.schemastaging.plural_form.one", "culture/language"),
    ("base.schemastaging.app_variant", "technology/computing"),
    ("freebase.type_profile", "technology/schema"),
    ("base.services.doctor", "science/medicine"),
    ("base.schemastaging.book_edition_extra.pub_date", "culture/literature"),
    ("base.schemastaging.administrative_division_extra", "places/territories"),
    ("time.time_zone", "science/time"),
])
def test_reviewed_semantics_follow_the_class_or_declaring_type(
    prefixes, taxonomy, entry_id, expected_topic,
):
    entry = taxonomy.entry(entry_id)
    assert entry is not None
    prefix = prefixes[freebase_paths.freebase_semantic_source(entry)]
    assert prefix[-1].key == expected_topic
    for capability in entry.capabilities:
        path = taxonomy.path_for(entry_id, capability)
        assert taxonomy.category(path[2]).label == prefix[-1].label


def test_opaque_namespace_is_not_a_guessed_topic_and_small_view_is_direct(
    ontology, prefixes, taxonomy,
):
    entry = taxonomy.entry("base.wutwut.topic")
    assert entry is not None
    assert entry.supports("class_select")
    prefix = prefixes[freebase_paths.freebase_semantic_source(entry)]
    assert tuple(part.key for part in prefix) == ("source-namespaces",)
    source_path = freebase_paths.freebase_schema_paths(
        (entry,), ontology.type_parents, prefixes=prefixes,
    )[entry.public_id]
    assert source_path[1].key == "domain:base.wutwut"
    assert source_path[1].label == "base / wutwut"
    path = taxonomy.path_for(entry.public_id, "class_select")
    assert taxonomy.category(path[1]).label == "Original ontology namespaces"

    view = SchemaView(
        "S0", taxonomy.digest, (entry.public_id,),
        bindings=(SchemaBinding(entry.public_id, entry.capabilities),),
    )
    navigator = SchemaNavigator(taxonomy)
    state = navigator.initial_state(view)
    frontier = navigator.frontier(view, state)
    assert frontier.visible_category_ids == ()
    assert frontier.direct_entry_ids == (entry.public_id,)
    assert navigator.next_disclosure(view, state, entry.public_id, "class_select").status == "ready"


@pytest.mark.parametrize("dataset", ["CWQ", "WebQSP", "GrailQA"])
def test_profile_artifact_and_actual_runtime_share_one_identity(dataset, artifact, ontology, taxonomy):
    declaration = profile_registry.resolve(dataset).schema_disclosure
    assert declaration.active.protocol == SCHEMA_DISCLOSURE_PROTOCOL_V2
    assert declaration.active.provider == artifact["provider_id"] == taxonomy.provider_id
    assert declaration.active.taxonomy_artifact.startswith("repo:")
    path = ROOT / declaration.active.taxonomy_artifact.removeprefix("repo:")
    assert path.resolve() == freebase_paths.FREEBASE_SCHEMA_TAXONOMY_ARTIFACT.resolve()
    assert declaration.active.taxonomy_digest in ("", taxonomy.digest)
    assert declaration.shadow is None
    assert catalog_provider.schema_taxonomy_for_backend(ontology) is taxonomy
    assert taxonomy.schema_version == SCHEMA_DISCLOSURE_VERSION
    provenance = schema_disclosure_provenance(taxonomy)
    assert provenance["provider_id"] == artifact["provider_id"]
    assert provenance["provider_source_digest"] == taxonomy.source_digest
    assert provenance["taxonomy_digest"] == taxonomy.digest
    assert provenance["ontology_digest"] == sha256_json([entry.to_dict() for entry in taxonomy.entries])
    assert provenance["schema_navigation_policy"] == artifact["navigation_policy"]


def test_entire_reviewed_artifact_is_bound_into_runtime_identity(artifact, ontology, taxonomy, monkeypatch):
    changed = copy.deepcopy(artifact)
    changed["description"] += " Identity regression fixture."
    monkeypatch.setattr(freebase_paths, "load_freebase_schema_taxonomy_artifact", lambda: changed)
    rebuilt = catalog_provider.freebase_schema_taxonomy(copy.deepcopy(ontology))
    assert rebuilt.entries == taxonomy.entries
    assert rebuilt.categories == taxonomy.categories
    assert rebuilt.source_digest != taxonomy.source_digest
    assert rebuilt.digest != taxonomy.digest
