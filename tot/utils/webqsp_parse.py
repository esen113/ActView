"""Canonical first official query and its accompanying topic provenance.

Both raw benchmark rows and normalized inference rows must describe the same
selected parse. Selection never ranks by answers or execution outcomes.
"""
from typing import Any, Dict, Iterable


def webqsp_parse_fields(parses: Iterable[Any]) -> Dict[str, Any]:
    parse_index, selected = None, {}
    for index, value in enumerate(parses or []):
        if not isinstance(value, dict):
            continue
        query = value.get("Sparql") or value.get("sparql") or value.get("SPARQL") or ""
        if str(query).strip():
            parse_index, selected = index, value
            break
    return {
        "sparql": str(selected.get("Sparql") or selected.get("sparql") or selected.get("SPARQL") or "").strip(),
        "topic_entity_mid": str(selected.get("TopicEntityMid") or "").strip(),
        "topic_entity_name": str(selected.get("TopicEntityName") or "").strip(),
        "parse_provenance": {"source": "official_webqsp_parse", "parse_index": parse_index,
                             "parse_id": selected.get("ParseId"), "annotator_id": selected.get("AnnotatorId")},
    }
