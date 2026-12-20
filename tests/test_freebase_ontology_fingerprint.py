"""Manifest identity follows effective inputs, not a second loader policy."""
import pytest

from tot.ontology.freebase_schema import freebase_schema_input_paths, load_freebase_schema
from tot.sft.validation_certificate import _ontology_fingerprint


def _root(tmp_path):
    ontology = tmp_path / "tot" / "ontology"
    ontology.mkdir(parents=True)
    return ontology


def _fingerprint(root, backend="freebase_sparql"):
    return _ontology_fingerprint(root, kg_backend=backend, environ={})


def test_fingerprint_and_loader_share_actual_fallback_and_empty_preferred_file(tmp_path):
    ontology = _root(tmp_path)
    fallback = ontology / "fb_roles.txt"
    fallback.write_text("example.item example.p type.int\n")
    first = _fingerprint(tmp_path)
    assert load_freebase_schema(ontology).property_range_map == {"example.p": "type.int"}
    assert freebase_schema_input_paths(ontology) == (fallback,)
    assert set(first["files"]) == {"tot/ontology/fb_roles.txt"}
    fallback.write_text("example.item example.p type.float\n")
    assert _fingerprint(tmp_path)["hash"] != first["hash"]
    preferred = ontology / "fb_roles.tsv"
    preferred.write_text("")
    second = _fingerprint(tmp_path)
    assert not load_freebase_schema(ontology).roles
    assert freebase_schema_input_paths(ontology) == (preferred,)
    fallback.write_text("example.item example.hidden type.text\n")
    assert _fingerprint(tmp_path) == second


@pytest.mark.parametrize("name", ["freebase_schema_taxonomy_v2.json", "freebase_schema.py", "freebase_schema_taxonomy.py"])
def test_fingerprint_covers_semantic_artifact_and_its_input_owners(tmp_path, name):
    ontology = _root(tmp_path)
    path = ontology / name
    path.write_text("first")
    before = _fingerprint(tmp_path)
    assert "tot/ontology/" + name in before["files"]
    path.write_text("second")
    assert _fingerprint(tmp_path)["hash"] != before["hash"]


def test_declaration_input_changes_identity_but_export_audit_does_not(tmp_path):
    from tests.test_export_freebase_schema_declarations import _graph, _page, _record
    from tot.scripts.export_freebase_schema_declarations import export_declarations

    ontology = _root(tmp_path)
    before = _fingerprint(tmp_path)
    directory = ontology / "fb_property_declarations"
    export_declarations(_graph(_page(_record("example.p"))), output_dir=directory,
                        ontology_dir=ontology, source_id="fixture")
    after = _fingerprint(tmp_path)
    assert load_freebase_schema(ontology).roles == {"example.p"}
    assert after["hash"] != before["hash"] and after["missing_files"] == []
    assert after["hash_method"] == "sha256-effective-schema-inputs-v2"
    assert set(after["files"]) == {
        "tot/ontology/fb_property_declarations/manifest.json",
        "tot/ontology/fb_property_declarations/properties.jsonl",
    }
    (directory / "differences.jsonl").write_text("audit-only change\n")
    assert _fingerprint(tmp_path) == after
    data = directory / "properties.jsonl"
    data.write_bytes(data.read_bytes().replace(b"type.int", b"type.float"))
    assert _fingerprint(tmp_path)["hash"] != after["hash"]
    with pytest.raises(ValueError, match="digest_mismatch"):
        load_freebase_schema(ontology)


def test_incomplete_publication_is_not_fingerprinted_as_absent(tmp_path):
    ontology = _root(tmp_path)
    before = _fingerprint(tmp_path)
    (ontology / "fb_property_declarations").mkdir()
    after = _fingerprint(tmp_path)
    assert after["hash"] != before["hash"]
    assert after["missing_files"] == [
        "tot/ontology/fb_property_declarations/manifest.json",
        "tot/ontology/fb_property_declarations/properties.jsonl",
    ]
    with pytest.raises(FileNotFoundError):
        load_freebase_schema(ontology)


def test_freebase_declarations_do_not_affect_other_backend_fingerprint(tmp_path):
    ontology = _root(tmp_path)
    before = _fingerprint(tmp_path, "kqapro")
    directory = ontology / "fb_property_declarations"
    directory.mkdir()
    (directory / "manifest.json").write_text("unrelated")
    assert _fingerprint(tmp_path, "kqapro") == before
