"""Offline, review-only semantic assignment proposals for schema inventories.

This is not a navigator or a runtime classifier. Callers supply schema-only
documents and an encoder; the output deliberately is NOT a semantic-path
artifact and cannot be loaded by ``semantic_path_prefixes`` without review.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
from typing import Callable, Mapping, Sequence


def proposal_digest(payload: object) -> str:
    return hashlib.sha256(json.dumps(
        payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
    ).encode()).hexdigest()


def semantic_topics(topic_book: Mapping) -> tuple[dict, ...]:
    if topic_book.get("format") != "schema_semantic_topic_book_v1":
        raise ValueError("semantic_topic_book_format_invalid")
    seen, topics = set(), []

    def visit(groups, path):
        if not isinstance(groups, list) or not groups:
            raise ValueError("semantic_topic_groups_invalid")
        for group in groups:
            key, label = str(group.get("key") or ""), str(group.get("label") or "")
            if not key or "/" in key or not label.strip():
                raise ValueError("semantic_topic_invalid")
            current = (*path, (key, label))
            path_key = "/".join(part[0] for part in current)
            if path_key in seen:
                raise ValueError(f"semantic_topic_duplicate:{path_key}")
            seen.add(path_key)
            if label.casefold() in {"other", "misc", "unknown", "general"}:
                raise ValueError(f"semantic_topic_uninformative:{path_key}")
            if group.get("children"):
                visit(group["children"], current)
                continue
            description = str(group.get("description") or "").strip()
            if not description:
                raise ValueError(f"semantic_topic_description_missing:{path_key}")
            topics.append({
                "path_key": path_key,
                "labels": [part[1] for part in current],
                "text": label + ". " + description,
            })

    visit(topic_book.get("groups"), ())
    if len(topics) < 2:
        raise ValueError("semantic_topics_insufficient")
    return tuple(sorted(topics, key=lambda item: item["path_key"]))


def propose_semantic_assignments(
    subjects: Sequence[Mapping],
    topic_book: Mapping,
    encode: Callable,
    *,
    encoder_metadata: Mapping,
    source_digest: str,
    text_field_weights: Mapping[str, float] | None = None,
) -> dict:
    """Rank fixed semantic topics; retain alternatives for human review.

    Source and topic ordering are canonical. Similarity and margin are review
    aids, never authority to publish a path or suppress an ontology entry.
    """
    import numpy as np

    topics = semantic_topics(topic_book)
    weights = dict(text_field_weights or {"text": 1.0})
    if any(not isinstance(weight, (int, float)) or not np.isfinite(weight) or weight <= 0 for weight in weights.values()):
        raise ValueError("semantic_text_weights_invalid")
    ordered = sorted((dict(subject) for subject in subjects), key=lambda item: item["source_key"])
    keys = [item["source_key"] for item in ordered]
    if not ordered or len(set(keys)) != len(keys):
        raise ValueError("semantic_subject_keys_invalid")
    if any(not key or any(not str(item.get(field) or "").strip() for field in weights) for key, item in zip(keys, ordered)):
        raise ValueError("semantic_subject_text_missing")

    def vectors(texts):
        result = np.asarray(encode(texts), dtype=np.float32)
        if result.ndim != 2 or result.shape[0] != len(texts) or not np.isfinite(result).all():
            raise ValueError("semantic_encoder_output_invalid")
        norm = np.linalg.norm(result, axis=1, keepdims=True)
        if (norm <= 0).any():
            raise ValueError("semantic_encoder_zero_vector")
        return result / norm

    topic_vectors = vectors([topic["text"] for topic in topics])
    scores = np.zeros((len(ordered), len(topics)), dtype=np.float32)
    for field, weight in sorted(weights.items()):
        subject_vectors = vectors([subject[field] for subject in ordered])
        if topic_vectors.shape[1] != subject_vectors.shape[1]:
            raise ValueError("semantic_encoder_dimension_mismatch")
        scores += (weight / sum(weights.values())) * (subject_vectors @ topic_vectors.T)
    assignments, counts, weighted_counts = [], Counter(), Counter()
    for subject, row in zip(ordered, scores):
        ranking = np.argsort(-row, kind="stable")[:3]
        candidates = [{
            "path_key": topics[int(index)]["path_key"],
            "similarity": round(float(row[int(index)]), 7),
        } for index in ranking]
        path_key = candidates[0]["path_key"]
        counts[path_key] += 1
        weighted_counts[path_key] += len(subject.get("entry_ids", ()))
        assignments.append({
            **subject,
            "proposed_path": path_key,
            "margin": round(candidates[0]["similarity"] - candidates[1]["similarity"], 7),
            "candidates": candidates,
        })
    return {
        "format": "schema_semantic_proposal_v1",
        "status": "unreviewed_proposal",
        "source_digest": source_digest,
        "subject_digest": proposal_digest(ordered),
        "topic_book_digest": proposal_digest(topic_book),
        "encoder": dict(encoder_metadata),
        "text_field_weights": weights,
        "topic_book": deepcopy(topic_book),
        "subject_count": len(ordered),
        "source_counts": dict(sorted(counts.items())),
        "entry_counts": dict(sorted(weighted_counts.items())),
        "assignments": assignments,
    }
