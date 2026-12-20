from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from tot.agent.catalog_provider import freebase_schema_entries
from tot.ontology.freebase_schema import load_freebase_schema
from tot.ontology.freebase_schema_taxonomy import (
    freebase_schema_paths, freebase_semantic_prefixes, freebase_semantic_source, freebase_semantic_subjects,
)
from tot.ontology.schema_semantic_proposal import propose_semantic_assignments, semantic_topics
from tot.ontology.schema_taxonomy import SchemaPathPart, semantic_path_prefixes
from tot.protocol.catalog import SchemaEntry
from tot.utils.json_io import read_json


def entries():
    return (
        SchemaEntry("film.film", ("class_select",)),
        SchemaEntry("film.film.runtime", ("filter", "order", "project"), domain_types=("film.film",), value_types=("type.float",)),
        SchemaEntry("film.film.director", ("hop", "filter", "project"), domain_types=("film.film",)),
        SchemaEntry("people.person", ("class_select",)),
    )


def topics():
    return {"format": "schema_semantic_topic_book_v1", "groups": [
        {"key": "culture", "label": "Culture", "children": [
            {"key": "film", "label": "Film", "description": "Films and filmmakers"},
            {"key": "music", "label": "Music", "description": "Music and musicians"},
        ]},
    ]}


def test_class_and_fields_share_one_semantic_source_not_one_per_node():
    canonical = entries()
    subjects = freebase_semantic_subjects(canonical * 1000, {})
    assert len(subjects) == 2
    assert subjects == freebase_semantic_subjects(reversed(canonical), {})
    film = subjects[0]
    assert film["source_key"] == "film.film"
    assert film["entry_ids"] == ["film.film", "film.film.director", "film.film.runtime"]
    assert film["property_examples"] == ["film.film.director", "film.film.runtime"]
    assert "runtime" in film["text"]
    assert set(film) == {"source_key", "label", "namespace", "entry_ids", "parent_ids", "parent_examples", "property_examples", "namespace_source_examples", "identity_text", "text"}


def test_explicit_declaring_type_takes_precedence_over_property_namespace():
    prop = SchemaEntry("base.staging.movie_extra.budget", ("filter",), domain_types=("film.film",))
    assert freebase_semantic_source(prop) == "film.film"
    assert freebase_semantic_subjects((prop,), {})[0]["namespace"] == "film"
    # Multiple declarations retain one canonical namespace path; they do
    # not choose the first declared domain or create duplicate entries.
    assert freebase_semantic_source(SchemaEntry("example.p", ("hop",), domain_types=("a", "b"))) == "example"


def test_unreviewed_namespaces_do_not_become_semantic_topics_by_default():
    prop = SchemaEntry("user.some_author.default_domain.naval_armament", ("class_select",))
    subject = freebase_semantic_subjects((prop,), {})[0]
    assert "some author" not in subject["text"]
    assert "naval armament" in subject["text"]
    assert subject["source_key"] == prop.public_id


def test_semantic_document_uses_superclass_not_storage_namespace_as_subject():
    entry = SchemaEntry("base.schemastaging.fish", ("class_select",))
    parents = {entry.public_id: ("common.topic", "biology.organism_classification")}
    policy = {"ignored_namespace_components": ["schemastaging"], "ignored_parent_ids": ["common.topic"]}
    subject = freebase_semantic_subjects((entry,), parents, context_policy=policy)[0]
    assert "schemastaging" not in subject["text"]
    assert "biology / organism classification" in subject["identity_text"]
    assert subject["parent_ids"] == ["biology.organism_classification", "common.topic"]
    assert subject["namespace"] == "base.schemastaging"


def test_abstract_ontology_facets_remain_metadata_not_topic_context():
    entry = SchemaEntry("people.person", ("class_select",))
    parents = {entry.public_id: ("base.type_ontology.agent", "base.type_ontology.animate", "common.topic")}
    subject = freebase_semantic_subjects((entry,), parents, context_policy={
        "ignored_parent_ids": ["common.topic"],
        "ignored_parent_namespaces": ["base.type_ontology"],
    })[0]
    assert subject["identity_text"] == "person; people."
    assert subject["parent_ids"] == list(parents[entry.public_id])


def test_domain_topic_uses_only_its_exact_namespace_schema_peers():
    keys = (
        "base.workshop.topic", "base.workshop.automobile_service",
        "base.workshop.car_repair", "base.workshop_notes.book",
        "base.empty.topic",
    )
    canonical = tuple(SchemaEntry(key, ("class_select",)) for key in keys)
    policy = {"namespace_topic_labels": ["topic"], "max_namespace_examples": 8}
    subjects = freebase_semantic_subjects(canonical, {}, context_policy=policy)
    assert subjects == freebase_semantic_subjects(reversed(canonical), {}, context_policy=policy)
    indexed = {subject["source_key"]: subject for subject in subjects}
    topic = indexed["base.workshop.topic"]
    assert topic["namespace_source_examples"] == ["base.workshop.automobile_service", "base.workshop.car_repair"]
    assert "automobile service; car repair" in topic["identity_text"]
    assert topic["identity_text"] == "workshop; automobile service; car repair."
    assert "Ontology types" not in topic["identity_text"]
    assert "book" not in topic["identity_text"]
    assert topic["entry_ids"] == ["base.workshop.topic"]
    assert indexed["base.workshop.car_repair"]["namespace_source_examples"] == []
    assert indexed["base.empty.topic"]["namespace_source_examples"] == []
    assert indexed["base.empty.topic"]["identity_text"] == "empty."
    assert indexed["base.empty.topic"]["label"] == "topic"


def test_prefix_mapping_is_complete_and_shared_with_runtime_path_binding():
    roots = {
        "film.film": (SchemaPathPart("culture/film", "Film and television"),),
        "people.person": (SchemaPathPart("society/people", "People and families"),),
    }
    paths = freebase_schema_paths(entries(), {}, prefixes=roots)
    assert {paths[key][0] for key in paths if key.startswith("film.")} == set(roots["film.film"])
    with pytest.raises(ValueError, match="semantic_source_missing:people.person"):
        freebase_schema_paths(entries(), {}, prefixes={"film.film": roots["film.film"]})


def test_reviewed_prefixes_keep_namespace_paths_and_resolve_only_unique_ancestors():
    artifact = {"format_version": 1, "groups": [
        {"key": "culture", "label": "Culture", "children": [
            {"key": "screen", "label": "Film", "source_keys": [
                "namespace:film", "source:base.override.special", "namespace:base.facets",
            ]},
        ]},
        {"key": "society", "label": "Society", "children": [
            {"key": "people", "label": "People", "source_keys": ["namespace:people"]},
        ]},
        {"key": "source-namespaces", "label": "Original ontology namespaces", "source_keys": ["policy:original_namespace"]},
    ], "ignored_ancestor_ids": ["common.topic"], "ignored_ancestor_namespaces": ["base.facets"]}
    sources = (
        "film.film", "base.wutwut.topic", "base.derived.actor", "base.override.special",
        "base.mixed.item", "base.opaque.item", "film.extra.item", "base.cycle.a",
    )
    canonical = tuple(SchemaEntry(key, ("class_select",)) for key in sources) + (
        SchemaEntry("base.field_alias", ("filter",), domain_types=("base.derived.actor",)),
    )
    parents = {
        "base.derived.actor": ("people.person", "common.topic"),
        "base.override.special": ("people.person",),
        "base.mixed.item": ("people.person", "film.film"),
        "base.opaque.item": ("base.facets.animate", "common.topic"),
        "base.cycle.a": ("base.cycle.b",), "base.cycle.b": ("base.cycle.a",),
    }
    prefixes = freebase_semantic_prefixes(canonical, parents, artifact)
    assert prefixes == freebase_semantic_prefixes(reversed(canonical), {key: tuple(reversed(value)) for key, value in parents.items()}, artifact)
    assert prefixes["film.film"][-1].key == "culture/screen"
    assert prefixes["base.derived.actor"][-1].key == "society/people"
    assert prefixes["base.override.special"][-1].key == "culture/screen"
    for key in ("base.wutwut.topic", "base.mixed.item", "base.opaque.item", "film.extra.item", "base.cycle.a"):
        assert [part.key for part in prefixes[key]] == ["source-namespaces"]
    paths = freebase_schema_paths(canonical, parents, prefixes=prefixes)
    assert paths["base.field_alias"][:2] == prefixes["base.derived.actor"]
    assert paths["base.wutwut.topic"][1].label == "base / wutwut"


def test_freebase_assignment_book_requires_explicit_namespace_policy():
    with pytest.raises(ValueError, match="namespace_policy_missing"):
        freebase_semantic_prefixes(entries(), {}, {
            "format_version": 1, "groups": [{"key": "film", "label": "Film", "source_keys": ["namespace:film"]}],
        })


def test_real_inventory_is_schema_only_complete_and_reproducible():
    ontology = load_freebase_schema(Path(__file__).resolve().parents[1] / "tot" / "ontology")
    canonical = freebase_schema_entries(ontology)
    subjects = freebase_semantic_subjects(canonical, ontology.type_parents)
    assert len(subjects) > 10000
    assert Counter(key for subject in subjects for key in subject["entry_ids"]) == Counter(entry.public_id for entry in canonical)
    assert subjects == freebase_semantic_subjects(reversed(canonical), ontology.type_parents)
    by_key = {subject["source_key"]: subject for subject in subjects}
    assert "type.object.name" in by_key["type.object"]["entry_ids"]
    assert "base.schemastaging.context_name" in by_key


def test_proposal_is_deterministic_review_only_and_retains_alternatives():
    subjects = [
        {"source_key": "z", "text": "z", "entry_ids": ["z"]},
        {"source_key": "a", "text": "a", "entry_ids": ["a", "a.p"]},
    ]
    def encoder(texts):
        return np.array([[1, 0] if text.startswith(("Film", "a")) else [0, 1] for text in texts])
    kwargs = dict(encoder_metadata={"encoder": "fixture"}, source_digest="ontology")
    first = propose_semantic_assignments(subjects, topics(), encoder, **kwargs)
    second = propose_semantic_assignments(list(reversed(subjects)), topics(), encoder, **kwargs)
    assert first == second
    assert first["status"] == "unreviewed_proposal"
    assert first["source_counts"] == {"culture/film": 1, "culture/music": 1}
    assert first["entry_counts"] == {"culture/film": 2, "culture/music": 1}
    assert len(first["assignments"][0]["candidates"]) == 2
    with pytest.raises(ValueError, match="artifact_version_invalid"):
        semantic_path_prefixes(first)


@pytest.mark.parametrize("vector", [[0, 0], [float("nan"), 1]])
def test_bad_encoder_outputs_fail_closed(vector):
    with pytest.raises(ValueError, match="semantic_encoder"):
        propose_semantic_assignments(
            [{"source_key": "a", "text": "a"}], topics(),
            lambda texts: [vector for _ in texts], encoder_metadata={}, source_digest="x",
        )


def test_subject_identity_can_outweigh_generic_property_words_offline():
    subject = {"source_key": "film", "identity_text": "film", "text": "generic properties"}
    def encoder(texts):
        return [[1, 0] if text.startswith(("Film", "film")) else [0, 1] for text in texts]
    proposal = propose_semantic_assignments(
        [subject], topics(), encoder, encoder_metadata={}, source_digest="x",
        text_field_weights={"identity_text": 0.75, "text": 0.25},
    )
    assert proposal["assignments"][0]["proposed_path"] == "culture/film"
    assert proposal["text_field_weights"] == {"identity_text": 0.75, "text": 0.25}


def test_frozen_topic_book_has_meaningful_bounded_branches():
    book = read_json(Path(__file__).resolve().parents[1] / "tot" / "ontology" / "freebase_semantic_topics_v2.json")
    assert len(book["groups"]) == 6
    assert all(len(group["children"]) <= 6 for group in book["groups"])
    assert len(semantic_topics(book)) == 36
