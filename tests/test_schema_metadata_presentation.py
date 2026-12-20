import copy

from tot.protocol.schema_display import render_schema_frontier


def test_shared_metadata_keeps_scopes_types_capabilities_labels_and_cursors():
    payload = {"scope": {"kind": "entity_set", "id": "S0"}, "categories": [],
               "entries": [{"public_id": f"field.{index}", "label": label,
                            "value_types": ["type.int"], "capabilities": ["filter", "order"],
                            "directions": ["forward"], "description": f"Description of {label}",
                            "aliases": [f"alias {index}"]}
                           for index, label in enumerate(["Height", "Width", "Length"])],
               "page_cursors": [{"parent_category_id": "metrics", "current_page_id": "metrics.p01",
                                 "next_page_id": "metrics.p02"}]}
    before = copy.deepcopy(payload)
    text = "\n".join(render_schema_frontier(payload))
    assert payload == before
    assert "S0 fields defaults (all entries): type=type.int; directions=forward; capabilities=filter/order" in text
    assert text.count("type=type.int") == text.count("capabilities=filter/order") == 1
    for entry in payload["entries"]:
        for key in ("public_id", "label", "description"):
            assert entry[key] in text
        assert entry["aliases"][0] in text
    assert "S0 category=metrics current_page=metrics.p01 next_page=metrics.p02" in text


def test_different_types_and_units_never_inherit_a_neighboring_entry_metadata():
    payload = {"scope": {"kind": "entity_set", "id": "S9"}, "entries": [
        {"public_id": "height", "value_types": ["quantity"], "units": ["metre"], "capabilities": ["filter"]},
        {"public_id": "date", "value_types": ["date"], "capabilities": ["filter"]}]}
    text = "\n".join(render_schema_frontier(payload))
    assert "S9 fields defaults (all entries): capabilities=filter" in text
    assert "height <type=quantity; units=metre>" in text
    assert "date <type=date>" in text


def test_repeated_category_descriptions_are_shown_once_without_losing_definitions():
    payload = {"scope": {"kind": "entity_set", "id": "S0"}, "categories": [
        {"category_id": "one", "label": "Common label", "description": "The full shared definition", "capabilities": ["filter"]},
        {"category_id": "two", "label": "Common label", "description": "The full shared definition", "capabilities": ["hop"]},
        {"category_id": "three", "label": "Different label", "description": "A distinct definition", "capabilities": ["hop"]}]}
    before = copy.deepcopy(payload)
    text = "\n".join(render_schema_frontier(payload))
    assert payload == before
    assert text.count("The full shared definition") == 1
    assert "A distinct definition" in text
    assert all(category["category_id"] in text for category in payload["categories"])
    payload["categories"][1]["description"] = "A conflicting definition"
    text = "\n".join(render_schema_frontier(payload))
    assert "The full shared definition" in text and "A conflicting definition" in text
    assert 'categories labelled "Common label"' not in text


def test_same_observation_schema_reference_requires_every_public_binding_to_match():
    from tot.protocol.schema_display import render_schema_frontier_reference
    from tests.test_schema_evidence_v2 import surface, evidence
    from tot.protocol.authorization import authorize
    entity = surface(kind="entity", scope_id="m.example").to_runtime_dict()
    result = surface(kind="entity_set", scope_id="S0").to_runtime_dict()
    assert "m.example" in render_schema_frontier_reference(result, entity)
    frontier = evidence(surface(kind="entity", scope_id="m.example"), surface())
    assert authorize({"name":"NodeFeature","args":{"from_set":"S0","attr":"height"}},frontier).allowed
    assert authorize({"name":"NodeFeature","args":{"id":"m.example","attr":"height"}},frontier).allowed
    for key in ("bindings", "entries", "categories", "page_cursors"):
        changed = copy.deepcopy(entity)
        changed[key] = [] if changed.get(key) else [{"different": True}]
        assert not render_schema_frontier_reference(result, changed)
