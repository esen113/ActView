"""Recall contracts over complete sources, independent of any question/GT."""
from __future__ import annotations

import copy
from itertools import product
import json
from pathlib import Path
import random
import re
import sqlite3
import subprocess
import sys
import unicodedata

import pytest

from tot.agent.entity_retrieval import (
    EntityRetrievalIndex,
    RETRIEVAL_CHANNELS,
    build_entity_retrieval_index,
    build_index_from_source,
    file_digest,
)


SOURCE = {"kind": "fixture_public_entities", "snapshot": "frozen-fixture-v1",
          "coverage": "all_public_entities_in_source"}


def test_channel_ablation_removes_short_alias_noise_without_losing_homonyms(tmp_path):
    records = [{"id": "creator", "name": "Allan Heinberg"},
               {"id": "homonym", "name": "Allan Heinberg"},
               {"id": "other", "name": "Frank Oz", "aliases": ["Bert"]}]
    with _build(tmp_path, records) as index:
        baseline = index.search("allan heinberg")
        ablated = index.search("allan heinberg", channels=RETRIEVAL_CHANNELS - {"legacy_trigram"})
        assert baseline.members == ("creator", "homonym", "other")
        assert ablated.members == ("creator", "homonym")
        assert ablated.receipt["complete"] is True
        assert ablated.receipt["exact_count"] == 2
        assert "legacy_trigram" not in ablated.receipt["matching"]
        assert "legacy_trigram" not in ablated.receipt["active_channels"]
        assert ablated.receipt["selection"] != baseline.receipt["selection"]
        assert ablated.receipt["candidate_digest"] != baseline.receipt["candidate_digest"]
        assert index.search("allan heinberg", channels=RETRIEVAL_CHANNELS).receipt == baseline.receipt


def test_exact_diagnostic_keeps_alias_postings_and_rejects_unknown_policies(tmp_path):
    with _build(tmp_path, [{"id": "a", "name": "Alpha", "aliases": ["Shared"]},
                           {"id": "b", "name": "Shared"},
                           {"id": "c", "name": "Shared Extra"}]) as index:
        result = index.search("SHARED", channels={"exact"})
        assert result.members == ("a", "b")
        assert result.receipt["matching"] == {"exact": "normalized_public_name_or_alias"}
        for channels in [set(), {"unknown"}, {"substring"}, "exact"]:
            with pytest.raises(ValueError, match="channels_invalid"):
                index.search("Shared", channels=channels)


def _build(tmp_path, records):
    directory = tmp_path / "index"
    build_entity_retrieval_index(records, directory, source=SOURCE)
    return EntityRetrievalIndex.open(directory)


def test_all_exact_and_alias_matches_survive_large_ambiguous_group(tmp_path):
    records = ({"id": f"n.{index:05d}", "name": "Shared Name"}
               for index in range(2200))
    with _build(tmp_path, records) as index:
        result = index.search("SHARED   name")
        assert result.members == tuple(f"n.{index:05d}" for index in range(2200))
        assert result.receipt["exact_count"] == 2200
        assert result.receipt["candidate_count"] == 2200
        assert result.receipt["complete"] is True
        assert result.backend_expr == {"op": "ids", "ids": list(result.members)}


def test_exact_partial_and_typo_names_use_one_fixed_union(tmp_path):
    records = [
        {"id": "physicist", "name": "Albert Einstein", "aliases": ["Einstein"]},
        {"id": "city", "name": "New York City", "aliases": ["NYC"]},
        {"id": "unrelated", "name": "Zanzibar"},
    ]
    with _build(tmp_path, records) as index:
        assert "physicist" in index.search("Einstein").members
        assert "physicist" in index.search("Albrt Einstien").members
        assert "city" in index.search("New York").members
        assert "city" in index.search("ＮＹＣ").members
        assert index.search("NYC").receipt["exact_count"] == 1
        assert index.search("zzzzzzzz").members == ()
        assert index.search("zzzzzzzz").backend_expr == {"op": "ids", "ids": []}


def test_duplicate_names_and_aliases_do_not_duplicate_members(tmp_path):
    with _build(tmp_path, [
        {"id": "a", "name": "One", "label": "ONE", "names": ["One"],
         "aliases": ["The One", "The One"]},
        {"id": "b", "name": "One"},
    ]) as index:
        result = index.search("One")
        assert result.members == ("a", "b")
        assert result.receipt["exact_count"] == 2
        assert index.manifest["name_count"] == 3


def test_descriptions_are_lexical_candidates_and_never_exact_identity(tmp_path):
    with _build(tmp_path, [
        {"id": "radio", "name": "A Person", "description": "inventor of radio"},
        {"id": "science", "name": "Another Person", "descriptions": ["physicist", "relativity pioneer"]},
        {"id": "name", "name": "inventor of radio"},
    ]) as index:
        result = index.search("inventor of radio")
        assert result.members == ("name", "radio")
        assert result.receipt["exact_count"] == 1
        assert result.receipt["description_match_count"] == 1
        assert "science" in index.search("physicist relativity").members
        assert index.manifest["description_count"] == 2
        # No synonyms are invented: lexical description recall is not semantic.
        assert index.search("wireless entrepreneur").members == ()


def test_approximate_group_has_no_hidden_candidate_budget(tmp_path):
    with _build(tmp_path, ({"id": f"n.{i:05d}", "name": "Shared Name Extra"} for i in range(1500))) as index:
        result = index.search("Shared Name")
        assert len(result.members) == 1500
        assert result.receipt["exact_count"] == 0
        assert result.receipt["approximate_count"] == 1500


def test_result_freezes_full_set_once_and_pages_without_retrieving_again(tmp_path):
    directory = tmp_path / "index"
    with _build(tmp_path, [{"id": str(i), "name": "Common"} for i in range(20)]) as index:
        result = index.search("Common")
        assert copy.deepcopy(result.backend_expr) is result.backend_expr
        assert copy.deepcopy(result.receipt) is result.receipt
    # Index is closed: paging and snapshot restore must only use frozen data.
    replay = copy.deepcopy(result)
    assert replay.receipt["candidate_digest"] == result.receipt["candidate_digest"]
    assert replay.backend_expr is result.backend_expr
    page, members = replay.page(limit=3), []
    while True:
        members.extend(page["members"])
        if not page["has_more"]:
            break
        page = replay.page(after_id=page["next_after"], limit=3)
    assert tuple(members) == result.members
    assert directory.is_dir()
    with pytest.raises(TypeError, match="immutable_json"):
        result.backend_expr["ids"].append("invented")


def test_runtime_is_read_only_and_never_builds_missing_index(tmp_path):
    with pytest.raises(ValueError, match="index_missing"):
        EntityRetrievalIndex(tmp_path / "missing")
    assert not (tmp_path / "missing").exists()
    with _build(tmp_path, [{"id": "a", "name": "Alpha"}]) as index:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            index._connection.execute("INSERT INTO entities VALUES ('b')")
        with pytest.raises(ValueError, match="query_empty"):
            index.search("   ")
        with pytest.raises(ValueError, match="text_invalid"):
            index.search(7)


def test_query_is_sql_data_including_metacharacters_and_long_token_lists(tmp_path):
    with _build(tmp_path, [{"id": "a", "name": "O'Reilly", "aliases": ["a OR b"]}]) as index:
        assert "a" in index.search("O'Reilly").members
        index.search("' OR 1=1; DROP TABLE names;--")
        assert index.search("O'Reilly").receipt["exact_count"] == 1
        index.search(" ".join(f"word{i}" for i in range(1100)))


def test_index_integrity_and_versions_fail_explicitly(tmp_path):
    directory = tmp_path / "index"
    with _build(tmp_path, [{"id": "a", "name": "Alpha"}]):
        pass
    manifest_path = directory / "manifest.json"
    original = json.loads(manifest_path.read_text())
    changed = dict(original, selection="other")
    manifest_path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="version_mismatch"):
        EntityRetrievalIndex(directory)
    manifest_path.write_text(json.dumps(original))
    with (directory / "entities.sqlite3").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="database_digest_mismatch"):
        EntityRetrievalIndex(directory)


def test_failed_and_duplicate_builds_do_not_publish_or_replace_artifacts(tmp_path):
    directory = tmp_path / "index"
    with pytest.raises(ValueError, match="duplicate_entity_id"):
        build_entity_retrieval_index([{"id": "a", "name": "A"}] * 2, directory, source=SOURCE)
    assert not directory.exists()
    assert not list(tmp_path.iterdir())
    build_entity_retrieval_index([{"id": "a", "name": "A"}], directory, source=SOURCE)
    before = (directory / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="already_exists"):
        build_entity_retrieval_index([], directory, source=SOURCE)
    assert (directory / "manifest.json").read_bytes() == before


def test_kb_source_indexes_every_entity_and_concept_with_automatic_snapshot(tmp_path):
    kb = tmp_path / "kb.json"
    kb.write_text(json.dumps({"entities": {"Q1": {"name": "Ada", "aliases": ["Ada Lovelace"]}},
                              "concepts": {"Q2": {"name": "mathematician"}}}))
    directory = tmp_path / "index"
    manifest = build_index_from_source(kb, directory, kind="kqapro")
    assert manifest["source"]["snapshot"] == file_digest(kb)
    assert manifest["entity_count"] == 2
    with EntityRetrievalIndex(directory) as index:
        assert index.search("Ada Lovelace").members == ("Q1",)
        assert index.search("mathematician").members == ("Q2",)


def test_public_jsonl_builder_is_streaming_and_cli_uses_shared_owner(tmp_path):
    source = tmp_path / "entities.jsonl"
    source.write_text('\n{"public_id":"m.a","label":"Alpha","aliases":["First"]}\n'
                      '{"id":"m.b","name":"Beta"}\n')
    directory = tmp_path / "index"
    command = [sys.executable, str(Path(__file__).resolve().parents[1] / "scripts" /
                                  "build_entity_retrieval_index.py"),
               "--entity-jsonl", str(source), "--output", str(directory)]
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    manifest = json.loads(completed.stdout)
    assert manifest["entity_count"] == 2
    assert manifest["source"]["snapshot"] == file_digest(source)
    with EntityRetrievalIndex(directory) as index:
        assert index.search("First").members == ("m.a",)


@pytest.mark.parametrize("record", [
    {"name": "missing ID"}, {"id": ""}, {"id": "a", "aliases": "not a list"},
    {"id": "a", "name": 42},
])
def test_invalid_source_rows_fail_before_publishing(tmp_path, record):
    with pytest.raises(ValueError, match="entity_retrieval_record"):
        build_entity_retrieval_index([record], tmp_path / "index", source=SOURCE)
    assert not (tmp_path / "index").exists()


def test_source_change_during_build_is_rejected_before_publication(tmp_path, monkeypatch):
    import tot.agent.entity_retrieval as owner

    source = tmp_path / "entities.jsonl"
    source.write_text('{"id":"a","name":"Alpha"}\n')
    original = owner.iter_public_entity_jsonl

    def changing_source(path):
        yield from original(path)
        source.write_text('{"id":"b","name":"Beta"}\n')

    monkeypatch.setattr(owner, "iter_public_entity_jsonl", changing_source)
    with pytest.raises(ValueError, match="source_changed_during_build"):
        build_index_from_source(source, tmp_path / "index", kind="public_entity_jsonl")
    assert not (tmp_path / "index").exists()


def _oracle_distance(left, right):
    """Unbanded full dynamic programming, independent of indexed filtering."""
    matrix = [[0] * (len(right) + 1) for _ in range(len(left) + 1)]
    for i in range(len(left) + 1):
        matrix[i][0] = i
    for j in range(len(right) + 1):
        matrix[0][j] = j
    for i in range(1, len(left) + 1):
        for j in range(1, len(right) + 1):
            matrix[i][j] = min(matrix[i - 1][j] + 1, matrix[i][j - 1] + 1,
                               matrix[i - 1][j - 1] + (left[i - 1] != right[j - 1]))
    return matrix[-1][-1]


def _oracle_normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _oracle_members(records, query):
    """Brute-force the declared union over every source name and entity."""
    query = _oracle_normalize(query)
    query_words = set(re.findall(r"\w+", query))
    word_text = " ".join(re.findall(r"\w+", query))
    query_grams = {word_text[i:i + 3] for i in range(len(word_text) - 2)}
    parts = re.findall(r"\w+", query)
    compact = "".join(parts)
    initialism = (compact if len(compact) >= 2 and compact.isalnum()
                  and (len(parts) == 1 or all(len(part) == 1 for part in parts)) else "")
    members = set()
    for record in records:
        names = [record.get("name", ""), record.get("label", ""),
                 *record.get("names", []), *record.get("aliases", [])]
        for raw_name in names:
            name = _oracle_normalize(raw_name)
            if not name:
                continue
            name_words = set(re.findall(r"\w+", name))
            name_text = " ".join(re.findall(r"\w+", name))
            name_grams = {name_text[i:i + 3] for i in range(len(name_text) - 2)}
            intersection = query_grams & name_grams
            initials = "".join(word[0] for word in re.findall(r"\w+", name))
            if (query in name
                    or _oracle_distance(query, name) <= (1 if len(query) <= 4 else 2)
                    or (query_words and all(any(_oracle_distance(qword, nword) <= (1 if len(qword) <= 4 else 2)
                                               for nword in name_words) for qword in query_words))
                    or (intersection and len(intersection) * 2 >= min(len(query_grams), len(name_grams)))
                    or (initialism and len(re.findall(r"\w+", name)) >= 2
                        and re.search(".*".join(map(re.escape, initialism)), initials))):
                members.add(record.get("public_id", record.get("id")))
                break
        description = " ".join([record.get("description", ""), *record.get("descriptions", [])])
        if query_words and len(query_words & set(re.findall(r"\w+", _oracle_normalize(description)))) * 2 >= len(query_words):
            members.add(record.get("public_id", record.get("id")))
    return tuple(sorted(members))


def test_edit_range_equals_exhaustive_oracle_including_zero_overlap_and_radius_boundary(tmp_path):
    # Exhaustive binary strings exercise repeated grams and the radius change;
    # Unicode/punctuation also check that filtering and verification agree.
    texts = ["".join(chars) for length in range(1, 8) for chars in product("ab", repeat=length)]
    texts += ["Li", "Lu", "bat", "cat", "a.b", "a b", "é", "e\u0301", "北京", "北亰", "Straße"]
    with _build(tmp_path, [{"id": str(i), "name": text} for i, text in enumerate(texts)]) as index:
        dictionary = dict(index._connection.execute("SELECT term_id, text FROM terms"))
        queries = ["".join(chars) for length in range(1, 7) for chars in product("ab", repeat=length)]
        queries += ["lu", "bat", "a.b", "a b", "é", "北亰", "strase"]
        for query in queries:
            radius = 1 if len(query) <= 4 else 2
            expected = {identifier for identifier, text in dictionary.items()
                        if _oracle_distance(query, text) <= radius}
            assert set(index._edit_terms(query)) == expected, query


def test_complete_union_equals_independent_brute_force_oracle(tmp_path):
    records = [
        {"id": "trade", "name": "North American Free Trade Agreement"},
        {"id": "space", "name": "National Aeronautics and Space Administration"},
        {"id": "country", "name": "The United States of America"},
        {"id": "person", "name": "Albert Einstein", "aliases": ["A. Einstein"]},
        {"id": "homonym", "name": "Albert Einstein"},
        {"id": "short", "name": "Li", "aliases": ["Cat"]},
        {"id": "accent", "name": "Élodie O'Neil"},
        {"id": "script", "name": "北京"},
        {"id": "description", "name": "A Person", "description": "inventor of radio"},
    ]
    generator = random.Random(174)
    for position in range(35):
        words = ["".join(generator.choices("abcde", k=generator.randrange(1, 8)))
                 for _ in range(generator.randrange(1, 4))]
        records.append({"id": f"random.{position}", "name": " ".join(words),
                        "aliases": [words[-1]], "description": " ".join(reversed(words))})
    queries = ["NAFTA", "N.A.S.A.", "USA", "Einsten", "Al", "lbert", "Lu", "bat",
               "ÉLODIE", "O'Nei", "北亰", "inventor radio", "wireless entrepreneur",
               "' OR 1=1", "de abc", "zzzzzzzz"]
    queries += ["".join(chars) for length in range(1, 5) for chars in product("ab", repeat=length)]
    with _build(tmp_path, records) as index:
        for query in queries:
            result = index.search(query)
            assert result.members == _oracle_members(records, query), query
            assert result.receipt["complete"] is True
            assert result.receipt["matching"] == index.manifest["matching"]


@pytest.mark.parametrize("query,target", [
    ("Lu", "short"), ("bat", "animal"), ("lbert", "person"), ("Al", "person"),
    ("Einsten", "person"), ("NAFTA", "trade"), ("N.A.F.T.A.", "trade"),
    ("NASA", "space"), ("USA", "country"), ("NYC", "city"),
])
def test_partial_typo_alias_and_initialism_contract(tmp_path, query, target):
    with _build(tmp_path, [
        {"id": "short", "name": "Li"}, {"id": "animal", "name": "cat"},
        {"id": "person", "name": "Albert Einstein"},
        {"id": "trade", "name": "North American Free Trade Agreement"},
        {"id": "space", "name": "National Aeronautics and Space Administration"},
        {"id": "country", "name": "The United States of America"},
        {"id": "city", "name": "New York City", "aliases": ["NYC"]},
    ]) as index:
        result = index.search(query)
        assert target in result.members
        assert result.receipt["exact_count"] == (1 if query == "NYC" else 0)


def test_fuzzy_verification_is_per_distinct_string_not_per_homonym(tmp_path, monkeypatch):
    import tot.agent.entity_retrieval as owner

    with _build(tmp_path, [{"id": str(i), "name": "Shared Name"} for i in range(2200)]) as index:
        assert index.manifest["name_count"] == 2200
        assert index.manifest["distinct_name_count"] == 1
        assert index.manifest["term_count"] == 3
        seen = []
        original = owner._within_edit_distance

        def observe(left, right, radius):
            seen.append((left, right))
            return original(left, right, radius)

        monkeypatch.setattr(owner, "_within_edit_distance", observe)
        result = index.search("Shard")
        assert len(result.members) == 2200
        assert len(seen) == len(set(seen)) <= 3


@pytest.mark.parametrize("older_metadata", [
    {"version": "tot.entity_retrieval.v1"}, {"database_schema": 2},
])
def test_older_indexes_require_explicit_rebuild(tmp_path, older_metadata):
    with _build(tmp_path, [{"id": "a", "name": "Alpha"}]):
        pass
    path = tmp_path / "index" / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest.update(older_metadata)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="version_mismatch:rebuild_index_from_public_source"):
        EntityRetrievalIndex(path.parent)
