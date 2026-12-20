from __future__ import annotations

import numpy as np

from tot.utils.relation_filter import RelationFilter


class _FakeProfileBuilder:
    def __init__(self) -> None:
        self.calls = []

    def encode_texts(self, texts, *, normalize, numpy_out):
        self.calls.append(list(texts))
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)


def test_relation_filter_batches_and_caches_missing_relation_vectors():
    relation_filter = RelationFilter()
    builder = _FakeProfileBuilder()
    relation_filter.builder = builder
    relation_filter.profile = {
        "emb": np.asarray([[1.0, 0.0]], dtype=np.float32),
        "weights": np.asarray([1.0], dtype=np.float32),
    }
    entries = [
        ("people.person.place_of_birth", "place of birth"),
        ("people.person.date_of_birth", "date of birth"),
        ("people.person.nationality", "nationality"),
    ]

    kept = relation_filter.filter_relations(entries)
    kept_again = relation_filter.filter_relations(entries)

    assert kept == entries
    assert kept_again == entries
    assert builder.calls == [[
        "people person place of birth",
        "people person date of birth",
        "people person nationality",
    ]]
