import json
import pytest

from tot.utils.json_io import (
    iter_trace_paths,
    open_json_text,
    read_json,
    resolve_json_path,
    trace_output_path,
    write_json,
)


@pytest.mark.parametrize("suffix", [".gz", ".xz"])
def test_compressed_json_and_jsonl_are_lossless_and_discoverable(tmp_path, suffix):
    path = tmp_path / ("q_trace.json" + suffix)
    payload = {"text": "完整观察证据 " * 1000, "snapshots": [{"set": "S0"}]}
    write_json(path, payload, compresslevel=3)
    assert read_json(path) == payload
    assert resolve_json_path(tmp_path / "q_trace.json") == path
    assert resolve_json_path(path) == path
    assert list(iter_trace_paths(tmp_path)) == [path]
    rows = tmp_path / ("rows.jsonl" + suffix)
    with open_json_text(rows, "w", compresslevel=3) as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    with open_json_text(rows, "r") as handle:
        assert [json.loads(line) for line in handle] == [payload]


def test_gzip_json_round_trip_and_trace_discovery(tmp_path, monkeypatch):
    monkeypatch.setenv("TOT_TRACE_COMPRESSION", "gzip")
    path = trace_output_path(tmp_path / "q1_trace.json")
    payload = {"text": "observation " * 1000, "snapshot": {"sets": ["S0"]}}

    write_json(path, payload)

    assert path.name == "q1_trace.json.gz"
    assert read_json(path) == payload
    assert resolve_json_path(tmp_path / "q1_trace.json") == path
    assert list(iter_trace_paths(tmp_path)) == [path]


def test_plain_json_remains_default(tmp_path, monkeypatch):
    monkeypatch.delenv("TOT_TRACE_COMPRESSION", raising=False)
    path = trace_output_path(tmp_path / "q2_trace.json")
    write_json(path, {"ok": True})

    assert path.name == "q2_trace.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {"ok": True}
