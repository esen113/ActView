from tot.env.graph_agent_env import _extract_sparql_from_parses
from tot.runtime_starting_points import project_runtime_starting_points
from tot.utils.webqsp_parse import webqsp_parse_fields


def test_raw_and_normalized_parse_share_ids_labels_and_sources(monkeypatch):
    monkeypatch.setenv("TOT_QUESTION_UNDERSTANDING", "legacy")
    parses = [{"Sparql": "", "TopicEntityMid": "m.unselected"},
              {"Sparql": "SELECT ?x WHERE {ns:m.start ns:r ?x}", "TopicEntityMid": "m.start",
               "TopicEntityName": "Public topic", "ParseId": "parse.first"},
              {"Sparql": "SELECT ?y WHERE {ns:m.other ns:r ?y}", "TopicEntityMid": "m.other"}]
    raw = {"Parses": parses}
    normalized = webqsp_parse_fields(parses)
    bundle = {"linear": [{"kind": "retrieve", "retrieve": {"anchor_id": "m.start", "keyword": "m.start"}}]}
    before = repr(raw)
    assert project_runtime_starting_points(bundle, raw) == project_runtime_starting_points(bundle, normalized)
    assert _extract_sparql_from_parses(raw) == normalized["sparql"]
    assert normalized["parse_provenance"]["parse_index"] == 1
    assert "m.other" not in repr(project_runtime_starting_points(bundle, raw))
    assert repr(raw) == before


def test_question_only_inputs_still_hide_all_parse_starts(monkeypatch):
    monkeypatch.setenv("TOT_QUESTION_UNDERSTANDING", "question_only")
    # Use the existing owner switch, rather than allowing a parse fallback to
    # override the question-only contract.
    monkeypatch.setattr("tot.question_understanding.question_only_enabled", lambda: True)
    assert not project_runtime_starting_points({}, {"Parses": [
        {"Sparql": "SELECT", "TopicEntityMid": "m.start"} ]})["anchors"]
