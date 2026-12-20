"""Complete, immutable candidate sets from a frozen public-entity index.

This is the only owner of retrieve-tree recall. Public names/aliases share one
distinct-string dictionary; its complete entity postings preserve homonyms.
The fixed public-text union includes substring, whole-name and token edit
distance, generated initialisms, and the original word/trigram/description
selection. There is no top-k. Approximate and generated matches are candidates,
never new aliases, identity proofs, or a claim of exhaustive semantic recall.

Indexes are built offline from complete public-entity sources. Runtime opens
them read-only and never reads a benchmark question, gold ID, or graph feature.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
from typing import Any, Iterable, Iterator, Mapping
import unicodedata

from tot.utils.immutable_json import freeze_json


INDEX_VERSION = "tot.entity_retrieval.v2"
DATABASE_SCHEMA_VERSION = 3
SELECTION = "complete_public_text_union_v2"
NORMALIZATION = "nfkc_casefold_whitespace_v1"
DATABASE_FILENAME = "entities.sqlite3"
MANIFEST_FILENAME = "manifest.json"
MATCHING = {
    "exact": "normalized_public_name_or_alias",
    "substring": "normalized_query_is_contiguous_substring_of_public_name_or_alias",
    "edit_metric": "levenshtein_unicode_codepoints_insert_delete_substitute",
    "edit_radius": "1_if_normalized_length_le_4_else_2",
    "edit_filter": "adaptive_distinct_character_grams_with_complete_zero_overlap_length_bucket",
    "token_edit": "each_unique_query_word_has_a_name_word_within_its_edit_radius",
    "initialism": "query_compact_alphanumeric_length_ge_2_is_subsequence_of_multiword_name_initials",
    "legacy_trigram": "nonempty_intersection_times_2_ge_smaller_distinct_word_trigram_count",
    "description": "description_word_intersection_times_2_ge_unique_query_word_count",
}
RETRIEVAL_CHANNELS = frozenset({
    "exact", "substring", "whole_edit", "token_edit", "initialism",
    "legacy_trigram", "description",
})


def normalize_entity_text(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("entity_retrieval_text_invalid")
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _words(value: str) -> tuple[str, ...]:
    return tuple(sorted(set(re.findall(r"\w+", value))))


def _grams(value: str) -> tuple[str, ...]:
    token = " ".join(re.findall(r"\w+", value))
    return tuple(sorted({token[i:i + 3] for i in range(len(token) - 2)}))


def _character_grams(value: str, size: int = 3) -> tuple[str, ...]:
    # These grams and the edit verifier use the SAME normalized code points.
    # The legacy punctuation-stripped grams above are a separate union member.
    return tuple(sorted({value[i:i + size] for i in range(len(value) - size + 1)}))


def _edit_radius(value: str) -> int:
    return 1 if len(value) <= 4 else 2


def _within_edit_distance(left: str, right: str, radius: int) -> bool:
    """Banded Levenshtein decision, O(radius * string length) work."""
    if left == right:
        return True
    if abs(len(left) - len(right)) > radius:
        return False
    infinity = radius + 1
    previous = {j: j for j in range(min(len(right), radius) + 1)}
    for i, left_character in enumerate(left, 1):
        current = {0: i} if i <= radius else {}
        for j in range(max(1, i - radius), min(len(right), i + radius) + 1):
            current[j] = min(previous.get(j, infinity) + 1,
                             current.get(j - 1, infinity) + 1,
                             previous.get(j - 1, infinity) + (left_character != right[j - 1]))
        if not current or min(current.values()) > radius:
            return False
        previous = current
    return previous.get(len(right), infinity) <= radius


def _initialism_query(normalized: str) -> str:
    parts = re.findall(r"\w+", normalized)
    if not parts or (len(parts) > 1 and any(len(part) != 1 for part in parts)):
        return ""
    compact = "".join(parts)
    return compact if len(compact) >= 2 and compact.isalnum() else ""


def _is_subsequence(needle: str, haystack: str) -> bool:
    remaining = iter(haystack)
    return all(character in remaining for character in needle)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def file_digest(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _member_digest(members: tuple[str, ...]) -> str:
    digest = hashlib.sha256(b"[")
    for index, member in enumerate(members):
        if index:
            digest.update(b",")
        digest.update(_json(member).encode("utf-8"))
    digest.update(b"]")
    return digest.hexdigest()


@dataclass(frozen=True)
class RetrievalResult:
    """One frozen selection; paging and replay never rerun retrieval."""

    members: tuple[str, ...]
    backend_expr: Mapping[str, Any]
    receipt: Mapping[str, Any]

    def page(self, *, after_id: str = "", limit: int = 128) -> dict[str, Any]:
        from bisect import bisect_right

        if type(limit) is not int or limit < 1 or not isinstance(after_id, str):
            raise ValueError("entity_retrieval_page_invalid")
        start = bisect_right(self.members, after_id) if after_id else 0
        selected = self.members[start:start + limit]
        more = start + len(selected) < len(self.members)
        return {"members": selected, "complete": True, "has_more": more,
                "next_after": selected[-1] if more else "",
                "candidate_digest": self.receipt["candidate_digest"]}


class EntityRetrievalIndex:
    """Read-only indexed recall without optional ML dependencies or hydration."""

    def __init__(self, index_dir: str | os.PathLike[str]):
        directory = Path(index_dir)
        manifest_path = directory / MANIFEST_FILENAME
        database_path = directory / DATABASE_FILENAME
        if not manifest_path.is_file() or not database_path.is_file():
            raise ValueError("entity_retrieval_index_missing")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("entity_retrieval_manifest_invalid") from exc
        if not isinstance(manifest, dict):
            raise ValueError("entity_retrieval_manifest_invalid")
        expected = {"version": INDEX_VERSION, "selection": SELECTION,
                    "normalization": NORMALIZATION, "matching": MATCHING,
                    "database_schema": DATABASE_SCHEMA_VERSION}
        if any(manifest.get(key) != value for key, value in expected.items()):
            raise ValueError("entity_retrieval_index_version_mismatch:rebuild_index_from_public_source")
        source = manifest.get("source")
        if not isinstance(source, dict) or not all(isinstance(source.get(key), str) and source[key]
                                                   for key in ("kind", "snapshot", "coverage")):
            raise ValueError("entity_retrieval_source_invalid")
        payload = {key: value for key, value in manifest.items() if key != "index_digest"}
        if manifest.get("index_digest") != _digest(payload):
            raise ValueError("entity_retrieval_manifest_digest_mismatch")
        if manifest.get("database_digest") != file_digest(database_path):
            raise ValueError("entity_retrieval_database_digest_mismatch")
        self.manifest = freeze_json(manifest)
        self._connection = sqlite3.connect(database_path.resolve().as_uri() + "?mode=ro&immutable=1")
        self._connection.execute("PRAGMA query_only=ON")
        try:
            if self._connection.execute("PRAGMA user_version").fetchone()[0] != DATABASE_SCHEMA_VERSION:
                raise ValueError("entity_retrieval_database_version_mismatch")
            # JSON table input avoids SQLite's variable limit on long queries.
            self._connection.execute("SELECT value FROM json_each('[]')").fetchall()
        except Exception:
            self._connection.close()
            raise

    @classmethod
    def open(cls, index_dir: str | os.PathLike[str]) -> "EntityRetrievalIndex":
        return cls(index_dir)

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "EntityRetrievalIndex":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _edit_terms(self, query: str) -> tuple[int, ...]:
        """All dictionary strings within the declared radius, never top-k.

        An edit destroys at most q distinct q-grams in either direction,
        so overlap >= max(gram_counts) - q * radius is a necessary condition.
        If that bound is nonpositive, zero-overlap strings MUST be considered.
        The length-indexed second branch handles those, including short names.
        """
        radius = _edit_radius(query)
        size = next((size for size in (3, 2, 1)
                     if len(_character_grams(query, size)) > size * radius), 1)
        grams = _character_grams(query, size)
        count_column = ("unigram_count", "bigram_count", "trigram_count")[size - 1]
        low, high = max(1, len(query) - radius), len(query) + radius
        sql = (
            "SELECT t.term_id, t.text FROM term_grams AS g JOIN terms AS t ON t.term_id=g.term_id "
            "WHERE g.gram IN (SELECT value FROM json_each(?)) AND t.length BETWEEN ? AND ? "
            f"GROUP BY t.term_id HAVING COUNT(*) >= MAX(t.{count_column}, ?) - ?"
        )
        parameters: list[Any] = [_json(grams), low, high, len(grams), size * radius]
        if len(grams) <= size * radius:
            sql += f" UNION SELECT term_id, text FROM terms WHERE length BETWEEN ? AND ? AND {count_column} <= ?"
            parameters.extend((low, high, size * radius))
        return tuple(identifier for identifier, text in self._connection.execute(sql, parameters)
                     if _within_edit_distance(query, text, radius))

    def _substring_names(self, query: str) -> set[int]:
        grams = _character_grams(query, min(3, len(query)))
        return {identifier for identifier, text in self._connection.execute(
            "SELECT n.name_id, t.text FROM term_grams AS g JOIN names AS n ON n.name_id=g.term_id "
            "JOIN terms AS t ON t.term_id=n.name_id WHERE g.gram IN (SELECT value FROM json_each(?)) "
            "GROUP BY n.name_id HAVING COUNT(*) = ?", (_json(grams), len(grams))) if query in text}

    def _initialism_names(self, query: str) -> set[int]:
        compact = _initialism_query(query)
        if not compact:
            return set()
        letters = tuple(sorted(set(compact)))
        return {identifier for identifier, text in self._connection.execute(
            "SELECT i.name_id, i.text FROM initial_letters AS l JOIN initials AS i ON i.name_id=l.name_id "
            "WHERE l.letter IN (SELECT value FROM json_each(?)) AND i.length >= ? "
            "GROUP BY i.name_id HAVING COUNT(*) = ?", (_json(letters), len(compact), len(letters)))
            if _is_subsequence(compact, text)}

    def search(self, query: str, *, channels: Iterable[str] | None = None) -> RetrievalResult:
        active = RETRIEVAL_CHANNELS if channels is None else frozenset(channels)
        if isinstance(channels, str) or not active <= RETRIEVAL_CHANNELS or "exact" not in active:
            raise ValueError("entity_retrieval_channels_invalid")
        normalized = normalize_entity_text(query)
        if not normalized:
            raise ValueError("entity_retrieval_query_empty")
        exact_names = {row[0] for row in self._connection.execute(
            "SELECT n.name_id FROM names AS n JOIN terms AS t ON t.term_id=n.name_id WHERE t.text=?", (normalized,))}
        substring_names = self._substring_names(normalized) if "substring" in active else set()
        distance_terms = ({normalized: self._edit_terms(normalized)}
                          if "whole_edit" in active else {})
        edit_names = {row[0] for row in self._connection.execute(
            "SELECT name_id FROM names WHERE name_id IN (SELECT value FROM json_each(?))",
            (_json(distance_terms.get(normalized, ())),))}
        initialism_names = self._initialism_names(normalized) if "initialism" in active else set()
        words = _words(normalized)
        token_names: set[int] = set()
        description_matches: set[str] = set()
        if words and "token_edit" in active:
            # Extra name words are allowed. Each query word expands to ALL
            # matching dictionary words before intersecting their postings.
            for position, word in enumerate(sorted(words, key=lambda text: (-len(text), text))):
                if word not in distance_terms:
                    distance_terms[word] = self._edit_terms(word)
                matches = {row[0] for row in self._connection.execute(
                    "SELECT DISTINCT name_id FROM words WHERE word_id IN (SELECT value FROM json_each(?))",
                    (_json(distance_terms[word]),))}
                token_names = matches if position == 0 else token_names & matches
                if not token_names:
                    break
        if words and "description" in active:
            description_matches = {row[0] for row in self._connection.execute(
                "SELECT entity_id FROM description_words "
                "WHERE word IN (SELECT value FROM json_each(?)) "
                "GROUP BY entity_id HAVING COUNT(*) * 2 >= ?", (_json(words), len(words)))}
        legacy_names: set[int] = set()
        grams = _grams(normalized)
        if grams and "legacy_trigram" in active:
            legacy_names = {row[0] for row in self._connection.execute(
                "SELECT n.name_id FROM grams AS g JOIN names AS n ON n.name_id=g.name_id "
                "WHERE g.gram IN (SELECT value FROM json_each(?)) "
                "GROUP BY n.name_id HAVING COUNT(*) * 2 >= MIN(n.legacy_gram_count, ?)",
                (_json(grams), len(grams)))}
        matched_names = exact_names | substring_names | edit_names | token_names | initialism_names | legacy_names
        selected, exact = set(description_matches), set()
        # Resolve complete postings once; thousands of homonyms do not repeat
        # fuzzy verification or allocate separate per-channel entity copies.
        for name_id, identifier in self._connection.execute(
                "SELECT name_id, entity_id FROM entity_names WHERE name_id IN (SELECT value FROM json_each(?))",
                (_json(sorted(matched_names)),)):
            selected.add(identifier)
            if name_id in exact_names:
                exact.add(identifier)
        members = tuple(sorted(selected))
        policy = {}
        matching = dict(self.manifest["matching"])
        if active != RETRIEVAL_CHANNELS:
            for key in ("exact", "substring", "token_edit", "initialism", "legacy_trigram", "description"):
                if key not in active:
                    matching.pop(key, None)
            if not active & {"whole_edit", "token_edit"}:
                for key in ("edit_metric", "edit_radius", "edit_filter"):
                    matching.pop(key, None)
            policy = {"active_channels": sorted(active)}
            policy["policy_digest"] = _digest({**policy, "matching": matching})
        receipt = freeze_json({
            "contract": INDEX_VERSION, "query": query, "normalized_query": normalized,
            "selection": SELECTION if not policy else "complete_public_text_channel_subset_v1",
            "index_digest": self.manifest["index_digest"],
            "matching": matching, "query_edit_radius": _edit_radius(normalized),
            "source": self.manifest["source"], "candidate_digest": _member_digest(members),
            "candidate_count": len(members), "exact_count": len(exact),
            "approximate_count": len(selected - exact), "complete": True,
            "description_match_count": len(description_matches),
            "matched_name_counts": {"substring": len(substring_names), "whole_edit": len(edit_names),
                                    "token_edit": len(token_names), "initialism": len(initialism_names),
                                    "legacy_trigram": len(legacy_names)},
            "semantic_exhaustiveness": "defined_public_text_selection_only",
            **policy,
        })
        return RetrievalResult(members, freeze_json({"op": "ids", "ids": members}), receipt)


def _record_texts(record: Mapping[str, Any]) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    if not isinstance(record, Mapping):
        raise ValueError("entity_retrieval_record_invalid")
    identifier = record.get("public_id", record.get("id"))
    if not isinstance(identifier, str) or not identifier.strip() or "\x00" in identifier:
        raise ValueError("entity_retrieval_record_id_invalid")
    values: list[str] = []
    for key in ("name", "label"):
        if record.get(key) is not None:
            if not isinstance(record[key], str):
                raise ValueError("entity_retrieval_record_name_invalid")
            values.append(record[key])
    for key in ("names", "aliases"):
        entries = record.get(key, ())
        if not isinstance(entries, (list, tuple)) or any(not isinstance(value, str) for value in entries):
            raise ValueError("entity_retrieval_record_name_invalid")
        values.extend(entries)
    descriptions = record.get("descriptions", ())
    if not isinstance(descriptions, (list, tuple)) or any(not isinstance(value, str) for value in descriptions):
        raise ValueError("entity_retrieval_record_description_invalid")
    descriptions = list(descriptions)
    if record.get("description") is not None:
        if not isinstance(record["description"], str):
            raise ValueError("entity_retrieval_record_description_invalid")
        descriptions.append(record["description"])
    normalized_names = tuple(sorted({normalize_entity_text(value) for value in values
                                    if normalize_entity_text(value)}))
    normalized_descriptions = tuple(sorted({normalize_entity_text(value) for value in descriptions
                                           if normalize_entity_text(value)}))
    return identifier, normalized_names, normalized_descriptions


def build_entity_retrieval_index(
    records: Iterable[Mapping[str, Any]], index_dir: str | os.PathLike[str], *, source: Mapping[str, Any],
) -> dict[str, Any]:
    """Consume a public source once and atomically publish a new index directory.

    The source must declare its actual coverage. This builder guarantees every
    input record is indexed; only the upstream export can attest KG coverage.
    Existing artifacts are never replaced and partial builds are never opened.
    """
    if not isinstance(source, Mapping) or not all(isinstance(source.get(key), str) and source[key]
                                                 for key in ("kind", "snapshot", "coverage")):
        raise ValueError("entity_retrieval_source_invalid")
    destination = Path(index_dir)
    if destination.exists():
        raise ValueError("entity_retrieval_index_already_exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".entity-retrieval-", dir=destination.parent))
    connection = None
    try:
        database = temporary / DATABASE_FILENAME
        connection = sqlite3.connect(database)
        connection.execute(f"PRAGMA user_version={DATABASE_SCHEMA_VERSION}")
        connection.executescript("""
            CREATE TABLE entities (entity_id TEXT PRIMARY KEY) WITHOUT ROWID;
            CREATE TABLE terms (term_id INTEGER PRIMARY KEY, text TEXT NOT NULL UNIQUE,
                                length INTEGER NOT NULL, unigram_count INTEGER NOT NULL,
                                bigram_count INTEGER NOT NULL, trigram_count INTEGER NOT NULL);
            CREATE INDEX terms_length ON terms(length);
            CREATE TABLE term_grams (gram TEXT NOT NULL, term_id INTEGER NOT NULL,
                                     PRIMARY KEY(gram, term_id)) WITHOUT ROWID;
            CREATE TABLE names (name_id INTEGER PRIMARY KEY, legacy_gram_count INTEGER NOT NULL);
            CREATE TABLE entity_names (name_id INTEGER NOT NULL, entity_id TEXT NOT NULL,
                                       PRIMARY KEY(name_id, entity_id)) WITHOUT ROWID;
            CREATE TABLE words (word_id INTEGER NOT NULL, name_id INTEGER NOT NULL,
                                PRIMARY KEY(word_id, name_id)) WITHOUT ROWID;
            CREATE TABLE grams (gram TEXT NOT NULL, name_id INTEGER NOT NULL,
                                PRIMARY KEY(gram, name_id)) WITHOUT ROWID;
            CREATE TABLE initials (name_id INTEGER PRIMARY KEY, text TEXT NOT NULL, length INTEGER NOT NULL);
            CREATE TABLE initial_letters (letter TEXT NOT NULL, name_id INTEGER NOT NULL,
                                          PRIMARY KEY(letter, name_id)) WITHOUT ROWID;
            CREATE TABLE description_words (word TEXT NOT NULL, entity_id TEXT NOT NULL,
                                            PRIMARY KEY(word, entity_id)) WITHOUT ROWID;
        """)

        @lru_cache(maxsize=65536)
        def term_id(text: str) -> int:
            grams = [_character_grams(text, size) for size in (1, 2, 3)]
            created = connection.execute(
                "INSERT OR IGNORE INTO terms(text, length, unigram_count, bigram_count, trigram_count) "
                "VALUES (?, ?, ?, ?, ?) RETURNING term_id", (text, len(text), *(len(group) for group in grams))).fetchone()
            if created is None:
                return connection.execute("SELECT term_id FROM terms WHERE text=?", (text,)).fetchone()[0]
            identifier = created[0]
            connection.executemany("INSERT INTO term_grams VALUES (?, ?)",
                                   ((gram, identifier) for group in grams for gram in group))
            return identifier

        source_digest = hashlib.sha256()
        entity_count = name_count = distinct_name_count = description_count = 0
        for record in records:
            identifier, names, descriptions = _record_texts(record)
            try:
                connection.execute("INSERT INTO entities VALUES (?)", (identifier,))
            except sqlite3.IntegrityError as exc:
                raise ValueError("entity_retrieval_duplicate_entity_id") from exc
            source_digest.update((_json({"id": identifier, "names": names,
                                        "descriptions": descriptions}) + "\n").encode("utf-8"))
            entity_count += 1
            description_count += bool(descriptions)
            connection.executemany("INSERT INTO description_words VALUES (?, ?)",
                                   ((word, identifier) for word in _words(" ".join(descriptions))))
            for name in names:
                name_id = term_id(name)
                grams = _grams(name)
                created = connection.execute(
                    "INSERT OR IGNORE INTO names VALUES (?, ?) RETURNING name_id", (name_id, len(grams))).fetchone()
                if created is not None:
                    distinct_name_count += 1
                    connection.executemany("INSERT INTO words VALUES (?, ?)",
                                           ((term_id(word), name_id) for word in _words(name)))
                    connection.executemany("INSERT INTO grams VALUES (?, ?)",
                                           ((gram, name_id) for gram in grams))
                    parts = re.findall(r"\w+", name)
                    if len(parts) >= 2:
                        initials = "".join(part[0] for part in parts)
                        connection.execute("INSERT INTO initials VALUES (?, ?, ?)", (name_id, initials, len(initials)))
                        connection.executemany("INSERT INTO initial_letters VALUES (?, ?)",
                                               ((letter, name_id) for letter in sorted(set(initials))))
                connection.execute("INSERT INTO entity_names VALUES (?, ?)", (name_id, identifier))
                name_count += 1
        term_count = connection.execute("SELECT COUNT(*) FROM terms").fetchone()[0]
        connection.commit()
        connection.close()
        connection = None
        manifest = {"version": INDEX_VERSION, "selection": SELECTION,
                    "normalization": NORMALIZATION, "matching": MATCHING,
                    "database_schema": DATABASE_SCHEMA_VERSION, "source": dict(source),
                    "records_digest": source_digest.hexdigest(), "entity_count": entity_count,
                    "name_count": name_count, "description_count": description_count,
                    "distinct_name_count": distinct_name_count, "term_count": term_count,
                    "database_digest": file_digest(database)}
        manifest["index_digest"] = _digest(manifest)
        (temporary / MANIFEST_FILENAME).write_text(_json(manifest) + "\n", encoding="utf-8")
        # fsync before rename: readers see either a complete artifact or none.
        for artifact in temporary.iterdir():
            with artifact.open("rb") as stream:
                os.fsync(stream.fileno())
        if destination.exists():
            raise ValueError("entity_retrieval_index_already_exists")
        temporary.rename(destination)
        return manifest
    finally:
        if connection is not None:
            connection.close()
        if temporary.exists():
            shutil.rmtree(temporary)


def iter_kqapro_records(kb: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    """Adapt the complete frozen KB, including public concept names."""
    if not isinstance(kb, Mapping) or any(not isinstance(kb.get(key), Mapping)
                                         for key in ("entities", "concepts")):
        raise ValueError("entity_retrieval_kb_invalid")
    for table in (kb["entities"], kb["concepts"]):
        for identifier, record in table.items():
            if not isinstance(record, Mapping):
                raise ValueError("entity_retrieval_record_invalid")
            yield {"id": identifier, "name": record.get("name", ""),
                   "aliases": record.get("aliases", []),
                   "description": record.get("description", ""),
                   "descriptions": record.get("descriptions", [])}


def iter_public_entity_jsonl(path: str | os.PathLike[str]) -> Iterator[Mapping[str, Any]]:
    """Stream public entity records, without loading an export into memory."""
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"entity_retrieval_jsonl_invalid:{line_number}") from exc
            if not isinstance(record, Mapping):
                raise ValueError(f"entity_retrieval_jsonl_invalid:{line_number}")
            yield record


def build_index_from_source(
    source_path: str | os.PathLike[str], index_dir: str | os.PathLike[str], *, kind: str,
) -> dict[str, Any]:
    """The CLI and callers share source adaptation, checksums, and index build."""
    path = Path(source_path)
    source = {"kind": kind, "snapshot": file_digest(path),
              "coverage": "all_public_entities_in_source"}
    if kind == "kqapro":
        with path.open("r", encoding="utf-8") as stream:
            records = iter_kqapro_records(json.load(stream))
    elif kind == "public_entity_jsonl":
        records = iter_public_entity_jsonl(path)
    else:
        raise ValueError("entity_retrieval_source_kind_invalid")
    def verified_records():
        yield from records
        if file_digest(path) != source["snapshot"]:
            raise ValueError("entity_retrieval_source_changed_during_build")

    return build_entity_retrieval_index(verified_records(), index_dir, source=source)
