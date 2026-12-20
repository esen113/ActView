import copy
import json

import pytest

from tot.protocol.evidence import feature_read_observation
from tot.protocol.results import result_contract


def decode(text):
    payload = json.loads(text.splitlines()[1].split(" ", 1)[1])
    if "value_groups" in payload:
        payload["values"] = [
            {**{key: value for key, value in group.items() if key != "values"}, "value": item}
            for group in payload.pop("value_groups") for item in group["values"]
        ]
    return payload


def test_compact_read_roundtrips_order_duplicates_and_mixed_types_without_mutation():
    values = [
        {"value": "Alpha", "datatype": "xsd:string"},
        {"value": "Alpha", "datatype": "xsd:string"},
        {"value": 12, "datatype": "quantity", "unit": "metre"},
        {"value": 15, "datatype": "quantity", "unit": "metre"},
        {"value": 15, "datatype": "quantity", "unit": "foot"},
        {"value": "Alpha", "datatype": "xsd:string"},
    ]
    read = feature_read_observation({"status": "complete", "complete": True,
                                     "requested_field": "height", "values": values})
    before = copy.deepcopy(read)
    text = result_contract.render_feature_reads({"S0.height": read})
    assert decode(text) == before == read


@pytest.mark.parametrize("status", ["complete", "incomplete", "failed"])
def test_empty_and_failed_reads_preserve_their_complete_receipt(status):
    read = {"status": status, "complete": status == "complete", "values": [],
            **({"error": "read_failed"} if status != "complete" else {})}
    assert decode(result_contract.render_feature_reads({"S0.name": read})) == read


def test_exact_name_display_is_redundant_but_projected_values_remain_public():
    read = {"status": "complete", "complete": True, "values": [
        {"value": "Alpha", "datatype": "xsd:string"}, {"value": "Beta", "datatype": "xsd:string"}]}
    text = result_contract.render_feature_reads({"S0.name": read}, display_values=["Alpha", "Beta"])
    assert "Display values:" not in text
    assert decode(text) == read
    quantity = {**read, "values": [{"value": 12, "datatype": "quantity", "unit": "metre"}]}
    text = result_contract.render_feature_reads({"S0.height": quantity}, display_values=["12 metre"])
    assert 'Display values: ["12 metre"]' in text
    date = {**read, "values": [{"value": "2001-01-01T00:00:00Z", "datatype": "xsd:dateTime"}]}
    text = result_contract.render_feature_reads({"S0.start": date}, display_values=["2001-01-01"])
    assert 'Display values: ["2001-01-01"]' in text


def test_all_large_result_values_survive_compaction():
    read = {"status": "complete", "complete": True, "values": [
        {"value": f"member-{index}", "datatype": "http://www.w3.org/2001/XMLSchema#string"}
        for index in range(700)]}
    text = result_contract.render_feature_reads({"S0.name": read})
    assert decode(text) == read
    assert len(text) < len(json.dumps(read)) / 2
