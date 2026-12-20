import pytest

from tot.protocol.identity import PublicIdentity, resolve_public_identity
from tot.protocol.catalog import SchemaEntry
from tot.protocol.evidence import grounding_values_match


def test_fixed_alias_resolves_to_an_explicit_identity_with_provenance():
    entry = PublicIdentity("Q60", "New York City", ("NYC",), "a" * 64)
    result = resolve_public_identity("NYC", [entry])
    assert result.status == "unique" and result.public_id == "Q60"
    assert result.to_dict()["candidates"][0]["source_digest"] == "a" * 64
    # Identity evidence is not a license to change ordinary string Compare.
    assert not grounding_values_match("NYC", "New York City", "string")


def test_ambiguous_name_retains_all_candidates_without_gold_tiebreak():
    entries = [PublicIdentity("film.2", "Film Two", ("Star Wars",), "b" * 64),
               PublicIdentity("film.1", "Film One", ("Star Wars",), "a" * 64)]
    result = resolve_public_identity("Star Wars", entries)
    assert result.status == "ambiguous" and result.public_id == ""
    assert [row.public_id for row in result.candidates] == ["film.1", "film.2"]
    assert resolve_public_identity("film.1", entries).public_id == "film.1"
    assert resolve_public_identity("Star War", entries).status == "not_found"


def test_schema_labels_are_class_references_but_not_invented_field_aliases():
    field = SchemaEntry("example.rooms", ("filter",), label="Guest Rooms", aliases=("Room count",))
    assert resolve_public_identity("Guest Rooms", [field.public_identity]).status == "not_found"
    assert resolve_public_identity("Room count", [field.public_identity]).public_id == "example.rooms"
    concept = SchemaEntry("example.city", ("class_select",), label="City")
    assert resolve_public_identity("City", [concept.public_identity]).public_id == "example.city"
    with pytest.raises(ValueError, match="duplicate_id"):
        resolve_public_identity("City", [concept.public_identity, concept.public_identity])
