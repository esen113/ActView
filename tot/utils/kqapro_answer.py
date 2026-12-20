from __future__ import annotations

from typing import Any, Mapping

from tot.protocol.answers import answer_contract


def render_kqapro_value(value: Any, graph: Any) -> str:
    resolver = None
    if graph is not None:
        resolver = lambda text: graph.label_for(text) if graph._is_node_id(text) else ""
    return answer_contract.render_public_value(value, label_resolver=resolver)


def answer_from_kqapro_handle(handle: Mapping[str, Any], graph: Any) -> str:
    resolver = None
    if graph is not None:
        resolver = lambda text: graph.label_for(text) if graph._is_node_id(text) else ""
    return " | ".join(
        answer_contract.values_from_handle(handle, label_resolver=resolver)
    )


def normalize_kqapro_answer(value: Any) -> str:
    # KQAPro values are case-insensitive, but punctuation in dates, URLs,
    # quantities, and identifiers remains semantically meaningful.
    return " ".join(str(value or "").strip().casefold().split())


def kqapro_exact_match(prediction: Any, gold: Any) -> bool:
    gold_values = list(gold) if isinstance(gold, (list, tuple, set)) else [gold]
    normalized_prediction = normalize_kqapro_answer(prediction)
    return any(
        normalized_prediction == normalize_kqapro_answer(item)
        for item in gold_values
    )
